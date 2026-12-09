import datetime as dt
from dataclasses import dataclass

from pydantic import BaseModel, EmailStr, Field, ValidationError, field_validator
from sqlalchemy.orm import Session

from app.db import Booking, new_id
from app.services.llm import complete
from app.services.memory import Message

_FIELD_ORDER = ("name", "email", "date", "time")
_HINTS = {
    "name": "your full name",
    "email": "a valid email address (like name@example.com)",
    "date": "a future date (YYYY-MM-DD, or something like 'next Monday')",
    "time": "a time (HH:MM, 24-hour, like 14:30)",
}


class BookingDetails(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")

    @field_validator("date")
    @classmethod
    def _real_future_date(cls, value: str) -> str:
        try:
            parsed = dt.date.fromisoformat(value)
        except ValueError as exc:  # e.g. 2026-02-31
            raise ValueError("not a real calendar date") from exc
        if parsed < dt.date.today():
            raise ValueError("date is in the past")
        return value


class Extraction(BaseModel):
    wants_booking: bool = False
    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None


@dataclass(frozen=True)
class BookingOutcome:
    reply: str
    booking_id: str | None


def _system_prompt() -> str:
    today = dt.date.today()
    return (
        f"Today is {today:%A}, {today.isoformat()}. Use it to resolve relative dates "
        "like 'tomorrow' or 'next Friday'.\n"
        "Read the conversation and return ONLY a JSON object with keys: "
        "wants_booking (true if the user is asking for, or in the middle of, booking an "
        "interview), name, email, date (YYYY-MM-DD), time (HH:MM, 24-hour).\n"
        "Rules: fill a field ONLY if the user explicitly stated it. If it was not "
        "stated, use null. NEVER guess, invent or use placeholder values. "
        "Use only details for the current booking request, not earlier completed bookings."
    )


def extract_booking(message: str, history: list[Message]) -> Extraction:
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    user_prompt = f"Conversation so far:\n{transcript}\n\nLatest user message: {message}"
    raw = complete(
        [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": user_prompt},
        ],
        json_mode=True,
        temperature=0.0,
    )
    try:
        data = Extraction.model_validate_json(raw)
    except ValidationError:
        return Extraction()  # unparseable output means no booking this turn

    user_text = " ".join([m["content"] for m in history if m["role"] == "user"] + [message])
    user_text = user_text.lower()
    # Anti-hallucination: name and email must literally appear in what the user typed.
    if data.name and data.name.strip().lower() not in user_text:
        data.name = None
    if data.email and data.email.strip().lower() not in user_text:
        data.email = None
    return data


def _ask_reply(missing: list[str], invalid: dict[str, str]) -> str:
    parts: list[str] = []
    if invalid:
        problems = "; ".join(f"{field} ({why})" for field, why in invalid.items())
        parts.append(f"Some details need fixing: {problems}.")
    if missing:
        needed = ", ".join(f"{f}: {_HINTS[f]}" for f in missing)
        parts.append(f"To book your interview, I still need your {needed}.")
    elif invalid:
        parts.append("Please send corrected values.")
    return " ".join(parts)


def handle_booking(db: Session, data: Extraction) -> BookingOutcome:
    payload = {f: v.strip() for f in _FIELD_ORDER if (v := getattr(data, f)) and v.strip()}
    try:
        details = BookingDetails.model_validate(payload)
    except ValidationError as exc:
        missing: list[str] = []
        invalid: dict[str, str] = {}
        for err in exc.errors():
            field = str(err["loc"][0])
            if err["type"] == "missing":
                missing.append(field)
            else:
                invalid[field] = err["msg"].removeprefix("Value error, ")
        missing.sort(key=_FIELD_ORDER.index)
        return BookingOutcome(_ask_reply(missing, invalid), None)

    booking = Booking(
        id=new_id(),
        name=details.name,
        email=str(details.email),
        date=details.date,
        time=details.time,
    )
    db.add(booking)
    db.commit()
    reply = (
        f"Booked! Interview for {details.name} on {details.date} at {details.time}. "
        f"Confirmation will go to {details.email}. (Booking ID: {booking.id})"
    )
    return BookingOutcome(reply, booking.id)