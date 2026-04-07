from dataclasses import dataclass
from typing import Optional
import re


# =========================
# Constants (Grammar Domain)
# =========================
VALID_INTENTS = {"book", "cancel", "status"}
VALID_CITIES = {"berlin", "paris", "london", "rome"}
VALID_DATES = {"today", "tomorrow", "monday"}
VALID_CLASSES = {"economy", "business"}


# =========================
# Data Model
# =========================
@dataclass
class Command:
    intent: str
    from_city: str
    to_city: str
    date: Optional[str] = None
    flight_class: Optional[str] = None


# =========================
# Semantic Validation
# =========================
def _validate_semantics(cmd: Command):
    if cmd.intent not in VALID_INTENTS:
        raise ValueError(f"Invalid intent: {cmd.intent}")

    if cmd.from_city not in VALID_CITIES:
        raise ValueError(f"Invalid from_city: {cmd.from_city}")

    if cmd.to_city not in VALID_CITIES:
        raise ValueError(f"Invalid to_city: {cmd.to_city}")

    if cmd.from_city == cmd.to_city:
        raise ValueError("from and to cities must differ")

    if cmd.date and cmd.date not in VALID_DATES:
        raise ValueError(f"Invalid date: {cmd.date}")

    if cmd.flight_class:
        if cmd.flight_class not in VALID_CLASSES:
            raise ValueError(f"Invalid class: {cmd.flight_class}")
        if cmd.intent != "book":
            raise ValueError("class is only allowed when intent == 'book'")


# =========================
# Renderer
# =========================
def render(cmd: Command) -> str:
    """
    Converts a Command object into canonical DSL string.
    Ensures correct ordering and constraints.
    """
    _validate_semantics(cmd)

    parts = [f"CMD({cmd.intent}", f",from={cmd.from_city}", f",to={cmd.to_city}"]

    if cmd.date:
        parts.append(f",date={cmd.date}")

    if cmd.flight_class:
        parts.append(f",class={cmd.flight_class}")

    parts.append(")")
    return "".join(parts)


# =========================
# Validator (Syntax + Semantics)
# =========================
DSL_PATTERN = re.compile(
    r"^CMD\(" r"(book|cancel|status)," r"from=(berlin|paris|london|rome)," r"to=(berlin|paris|london|rome)" r"(?:,date=(today|tomorrow|monday))?" r"(?:,class=(economy|business))?" r"\)$"
)


def validate(dsl: str) -> bool:
    """
    Returns True if DSL string is syntactically and semantically valid.
    """
    match = DSL_PATTERN.fullmatch(dsl)
    if match is None:
        return False

    groups = match.groups()

    intent = groups[0]
    from_city = groups[1]
    to_city = groups[2]
    date = groups[3]  # may be None
    flight_class = groups[4]  # may be None

    # Semantic checks
    if from_city == to_city:
        return False

    if flight_class and intent != "book":
        return False

    return True


# =========================
# Parser
# =========================
def parse(dsl: str) -> Command:
    """
    Parses a valid DSL string into a Command object.
    Raises ValueError on invalid input.
    """
    if not validate(dsl):
        raise ValueError(f"Invalid DSL: {dsl}")

    match = DSL_PATTERN.fullmatch(dsl)
    groups = match.groups()

    intent = groups[0]
    from_city = groups[1]
    to_city = groups[2]
    date = groups[3]
    flight_class = groups[4]

    return Command(intent=intent, from_city=from_city, to_city=to_city, date=date, flight_class=flight_class)


def exact_match(predictions: list[str], targets: list[str]) -> float:
    """
    Fraction of predictions that exactly match ground truth strings.
    """
    assert len(predictions) == len(targets), "Length mismatch"

    correct = sum(p == t for p, t in zip(predictions, targets))
    return correct / len(predictions) if predictions else 0.0


def syntax_valid_rate(predictions: list[str]) -> float:
    """
    Fraction of predictions that pass the DSL validator (ignores correctness).
    """
    if not predictions:
        return 0.0

    valid = sum(validate(p) for p in predictions)
    return valid / len(predictions)


def slot_accuracy(predictions: list[str], targets: list[str]) -> float:
    """
    Measures accuracy across individual fields (intent, from, to, date, class).
    """
    assert len(predictions) == len(targets), "Length mismatch"

    fields = ["intent", "from_city", "to_city", "date", "flight_class"]  # (specific to this grammar)

    total_slots = 0
    correct_slots = 0

    for p, t in zip(predictions, targets):
        try:
            p_cmd = parse(p)
            t_cmd = parse(t)

            for f in fields:
                total_slots += 1
                if getattr(p_cmd, f) == getattr(t_cmd, f):
                    correct_slots += 1

        except ValueError:
            # if invalid, count all slots as wrong
            total_slots += len(fields)

    return correct_slots / total_slots if total_slots > 0 else 0.0


# =========================
# Example Usage / Tests
# =========================
if __name__ == "__main__":
    # Valid command
    cmd = Command(intent="book", from_city="berlin", to_city="paris", date="tomorrow", flight_class="economy")

    # Render
    dsl = render(cmd)
    print("Rendered:", dsl)

    # Validate
    print("Is valid?", validate(dsl))

    print(parse("CMD(book,from=london,to=rome,class=economy)"))

    # Parse
    parsed = parse(dsl)
    print("Parsed:", parsed)

    print("\n--- Edge Cases ---")

    test_cases = [
        "CMD(status,from=london,to=rome)",  # valid
        "CMD(cancel,from=rome,to=berlin,date=today)",  # valid
        "CMD(book,from=berlin,to=paris,class=business)",  # valid
        "CMD(book,from=berlin,to=paris,date=monday,class=economy)",  # valid
        "CMD(book,from=berlin,to=berlin)",  # invalid
        "CMD(cancel,from=rome,to=paris,class=economy)",  # invalid
        "CMD(book,to=paris,from=berlin)",  # invalid order
        "CMD(book,from=berlin,to=paris,class=economy,date=today)",  # wrong order
        "CMD(foo,from=berlin,to=paris)",  # invalid intent
        "CMD(book,from=nyc,to=paris)",  # invalid city
    ]

    for t in test_cases:
        print(f"{t} -> {validate(t)}")

    preds = [
        "CMD(book,from=berlin,to=paris,date=tomorrow,class=economy)",
        "CMD(status,from=london,to=rome)",
        "CMD(cancel,from=rome,to=paris)",  # invalid
    ]

    targets = [
        "CMD(book,from=berlin,to=paris,date=tomorrow,class=economy)",
        "CMD(status,from=london,to=rome)",
        "CMD(cancel,from=rome,to=berlin)",
    ]

    print("EM:", exact_match(preds, targets))
    print("SVR:", syntax_valid_rate(preds))
    print("Slot Acc:", slot_accuracy(preds, targets))
