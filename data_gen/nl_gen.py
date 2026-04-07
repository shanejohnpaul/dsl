import random
from dsl.grammar import Command

# ======================
# 1. Vocabulary
# ======================
BOOK_VERBS = ["book", "reserve", "get", "arrange", "find", "schedule"]
FLIGHT_WORDS = ["flight", "ticket", "trip", "ride"]

FILLERS = [
    "",
    "please",
    "hey",
    "hi",
    "actually",
    "I'd like to",
    "I want to",
    "can you",
    "could you",
    "I need to",
]

STATUS_PHRASES = [
    "what's the status of",
    "check the status of",
    "tell me the status of",
    "any update on",
    "what's going on with",
    "give me the update on",
]

CANCEL_PHRASES = [
    "cancel",
    "call off",
    "remove",
    "delete",
    "abort",
    "stop",
]

DATE_VARIATIONS = [
    "on {date}",
    "for {date}",
    "{date}",
    "scheduled {date}",
    "leaving {date}",
]

CLASS_VARIATIONS = [
    "in {flight_class} class",
    "{flight_class}",
    "{flight_class} seat",
    "{flight_class} ticket",
]

# ======================
# 2. Templates (STATIC)
# ======================

BOOK_TEMPLATES = [
    "{verb} a {flight_word} from {from_city} to {to_city}",
    "{verb} a {flight_word} to {to_city} from {from_city}",
    "{from_city} to {to_city} {verb} a {flight_word}",
    "{verb} something from {from_city} to {to_city}",
    "I need {verb} a {flight_word} from {from_city} to {to_city}",
]

CANCEL_TEMPLATES = [
    "{phrase} my flight from {from_city} to {to_city}",
    "{phrase} trip {from_city} to {to_city}",
    "{phrase} the booking from {from_city} to {to_city}",
    "I want to {phrase} my flight {from_city} to {to_city}",
]

STATUS_TEMPLATES = [
    "{phrase} my flight from {from_city} to {to_city}",
    "{phrase} flight {from_city} to {to_city}",
    "I want to know about flight {from_city} to {to_city}",
    "what's happening with flight {from_city} to {to_city}",
]

# ======================
# 3. Helpers
# ======================


def maybe(prob=0.5):
    return random.random() < prob


def finalize_sentence(text: str, intent: str) -> str:
    text = text.strip().capitalize()

    if intent == "status":
        return text + ("?" if random.random() < 0.7 else "")

    elif intent in {"book", "cancel"}:
        r = random.random()
        if r < 0.6:
            return text
        elif r < 0.85:
            return text + "."
        else:
            return text + "!"

    return text


def add_date(text: str, date: str) -> str:
    if not date:
        return text
    phrase = random.choice(DATE_VARIATIONS)
    return text + " " + phrase.format(date=date)


def add_class(text: str, flight_class: str) -> str:
    if not flight_class:
        return text
    phrase = random.choice(CLASS_VARIATIONS)
    return text + " " + phrase.format(flight_class=flight_class)


# ======================
# 4. Main Generator
# ======================


def generate_nl(cmd: Command) -> str:
    parts = []

    # Prefix filler
    if random.random() < 0.3:
        parts.append(random.choice(FILLERS))

    # -------- BOOK --------
    if cmd.intent == "book":
        template = random.choice(BOOK_TEMPLATES)
        verb = random.choice(BOOK_VERBS)
        flight_word = random.choice(FLIGHT_WORDS)

        sentence = template.format(
            verb=verb,
            flight_word=flight_word,
            from_city=cmd.from_city,
            to_city=cmd.to_city,
        )

        sentence = add_date(sentence, cmd.date)
        sentence = add_class(sentence, cmd.flight_class)

    # -------- CANCEL --------
    elif cmd.intent == "cancel":
        template = random.choice(CANCEL_TEMPLATES)
        phrase = random.choice(CANCEL_PHRASES)

        sentence = template.format(
            phrase=phrase,
            from_city=cmd.from_city,
            to_city=cmd.to_city,
        )

        sentence = add_date(sentence, cmd.date)

    # -------- STATUS --------
    elif cmd.intent == "status":
        template = random.choice(STATUS_TEMPLATES)
        phrase = random.choice(STATUS_PHRASES)

        sentence = template.format(
            phrase=phrase,
            from_city=cmd.from_city,
            to_city=cmd.to_city,
        )

        sentence = add_date(sentence, cmd.date)

    else:
        raise ValueError(f"Unknown intent: {cmd.intent}")

    parts.append(sentence)

    final = " ".join(p for p in parts if p)
    return finalize_sentence(final, cmd.intent)
