# Palm Mind RAG Backend

This is my backend for the Palm Mind AI intern task. It is built with Python and FastAPI and has no UI. It has two APIs:

1. `POST /ingest` takes a PDF or TXT file, splits it into chunks, makes embeddings, and stores them in Qdrant.
2. `POST /chat` answers questions from the uploaded documents. It remembers the recent conversation and can also book an interview.

The RAG part is plain Python. I did not use LangChain, FAISS, Chroma, PyTorch, or any local model.

## What I used

- FastAPI and uvicorn for the API. It runs directly on my machine, not in Docker.
- Qdrant `v1.20.3` in Docker for the vectors.
- Redis `7-alpine` in Docker for the recent chat messages.
- SQLite with SQLAlchemy for document info and bookings (file: `app.db`).
- Gemini `gemini-embedding-001` for embeddings, always 768 dimensions.
- Any OpenAI-compatible LLM for answers (I used Groq with `openai/gpt-oss-20b`).
- Pydantic and pydantic-settings for validation and config.

## Project layout

```
app/
  main.py            app start, creates tables
  config.py          settings from .env, plus the 768 constant
  db.py              SQLAlchemy models (Document, Booking)
  routers/
    health.py        GET /health
    ingest.py        POST /ingest
    chat.py          POST /chat
  services/
    parser.py        reads PDF and TXT
    chunker.py       the two chunking strategies
    embeddings.py    the one embed_texts() function
    vector_store.py  everything that talks to Qdrant
    memory.py        Redis chat history
    llm.py           calls the LLM
    rag.py           rewrite, retrieve, answer
    booking.py       booking extraction and saving
tests/
docker-compose.yml
requirements.txt
.env.example
```

## What you need first

- Python 3.11 or newer
- Docker Desktop, and it must be running
- A Gemini API key (from https://aistudio.google.com)
- An API key for an OpenAI-compatible LLM provider, for example Groq

## How to run it (Windows PowerShell)

```powershell
git clone <repo-url>
cd <repo-folder>

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env
```

Now open `.env` and put your real keys in it. Do not commit this file.

Start Qdrant and Redis:

```powershell
docker compose up -d
```

Start the API:

```powershell
uvicorn app.main:app --reload
```

Leave that terminal open. In a second terminal, check that everything is up:

```powershell
curl.exe -i http://127.0.0.1:8000/health
```


## The .env file

| Name | What it is |
|---|---|
| `LLM_BASE_URL` | Base URL of the LLM API, for example `https://api.groq.com/openai/v1` |
| `LLM_API_KEY` | Your key for that provider |
| `LLM_MODEL` | A chat model your account can use |
| `GEMINI_API_KEY` | Your Gemini key, used only for embeddings |
| `QDRANT_URL` | Default `http://localhost:6333` |
| `REDIS_URL` | Default `redis://localhost:6379/0` |
| `DATABASE_URL` | Default `sqlite:///./app.db` |

The embedding model name and the 768 dimension are not in `.env`. They are constants in `app/config.py`. I did this on purpose because ingest and chat must always use the same model and size. If they change, every vector already stored becomes wrong.

LLM providers remove models from time to time. If you get a 404 saying the model does not exist, see the troubleshooting section.

## Docker setup

`docker-compose.yml` runs only Qdrant and Redis.

- Qdrant uses the pinned tag `v1.20.3` (not `latest`), has a 1 GB memory limit, and stores data in a named volume called `qdrant_data`, so the vectors stay after a restart.
- Redis has a 192 MB container limit. Inside it, `maxmemory` is 128mb with the `allkeys-lru` policy. Persistence is turned off because chat history is only a cache.
- Both ports are bound to `127.0.0.1` so they are not open to the network.

## API

### POST /ingest

This is a multipart form with two fields:

- `file`: a `.pdf` or `.txt`, max 10 MB
- `chunking_strategy`: `fixed_overlap` or `paragraph_recursive` (default is `paragraph_recursive`)

Response codes:

| Code | Meaning |
|---|---|
| 201 | Done. Returns `document_id`, `filename`, `chunking_strategy`, `chunk_count` |
| 413 | File is bigger than 10 MB |
| 415 | File type is not `.pdf` or `.txt` |
| 422 | File is empty, broken, encrypted, or a scanned PDF with no text |
| 502 | Gemini or Qdrant failed. Anything half saved is rolled back |

The two chunking strategies:

- `fixed_overlap` cuts the text every 800 characters and repeats the last 100 characters at the start of the next chunk. It can cut in the middle of a word.
- `paragraph_recursive` splits on blank lines first, then single new lines, then sentences. Then it packs the pieces together up to 800 characters. It has no overlap.

Chunking is done page by page, so every chunk has one correct page number.

### POST /chat

JSON body with `session_id` and `message`.

- `sources` only lists the chunks the answer actually cited, with their `page_number`.
- If the documents do not have the answer, the reply says so and `sources` is empty.

## How /chat works

1. Load the last few messages for the session from Redis.
2. Ask the LLM if the user wants to book an interview (this also pulls out any booking details).
3. If yes, go to the booking flow. If not, go to the RAG flow.
4. Save the user message and the reply back to Redis.

RAG flow:

1. Rewrite the question into a standalone question, so "what about the second one?" still works. This step is skipped when there is no history.
2. Embed it with `embed_texts()`. This is the same function ingest uses, so it is the same model and 768 dimensions.
3. Get the top 5 chunks from Qdrant.
4. Ask the LLM to answer only from those chunks and to cite them like `[1]`. If the answer is not there, it must say it could not find it.

Booking flow:

1. The LLM returns `name`, `email`, `date`, `time`. Anything the user did not say must be null.
2. The code drops a name or email if it does not literally appear in what the user typed. This stops the model from making things up.
3. Today's date is given to the LLM so words like "tomorrow" or "next Monday" work.
4. Pydantic checks the email, the date (`YYYY-MM-DD`, a real date, not in the past) and the time (`HH:MM`).
5. If something is missing or wrong, the reply asks only for those fields. Nothing is saved.
6. If everything is valid, it is saved in SQLite and the booking ID is returned.

## Why I made these choices

- **Per-page chunking.** Each chunk has exactly one page number, so citations are correct. The downside is that a sentence crossing a page break gets split.
- **Point IDs use uuid5 of `document_id:chunk_index`.** Uploading the same thing again overwrites the points instead of making duplicates.
- **Vectors first, SQLite row last.** The SQLite row is the final step. If anything fails before it, the vectors for that document are deleted.
- **One `embed_texts()`.** Ingest and chat both use it. Only the task label is different (`RETRIEVAL_DOCUMENT` for files, `RETRIEVAL_QUERY` for questions). The vectors are also normalized to length 1.
- **Redis is only a cache.** It keeps the last 6 turns of user and assistant text for 1 hour. Retrieved chunks are never put in Redis. If Redis is down, `/chat` still works, it just has no history.
- **The endpoints are normal `def`, not `async`.** The Gemini, Qdrant and LLM clients are blocking, so FastAPI runs them in a thread pool.
- **Bookings are in SQLite, not Redis.** A booking must not disappear when the cache fills up.

## Known limits

- No OCR. A PDF with only images is rejected. A PDF with some text pages and some scanned pages is accepted, and only the text pages are indexed.
- There is no similarity score cutoff. "Not in the documents" depends on the LLM following the prompt.
- Greetings like "hello" go through the RAG flow, so they get the "could not find" reply.
- A small LLM can get relative dates wrong. The confirmation message shows the exact date that was saved.
- PDFs with multi-column layouts can have their text read in a mixed-up order.
- No login or auth. Tables are made with `create_all`.
- If Redis loses the session in the middle of a booking, the user has to type the details again.

## Tests

```powershell
python -m pytest -q
```

`test_chunking.py` needs nothing running. `test_chunk3.py` and `test_memory.py` need Docker running and real keys in `.env`.

## Troubleshooting

**Port already in use for Redis or Qdrant.

**LLM says model does not exist (404).** :

Pick a normal chat model from the list and put it in `LLM_MODEL`.

**I changed .env but nothing changed.** Restart uvicorn. `--reload` only watches Python files, not `.env`.

**Docker uses too much RAM.** Create the file `%UserProfile%\.wslconfig` with this inside: