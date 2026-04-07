import random
from dsl.grammar import Command, VALID_INTENTS, VALID_CITIES, VALID_DATES, VALID_CLASSES


def sample_command() -> Command:
    intent = random.choice(list(VALID_INTENTS))

    # ensures from != to
    from_city, to_city = random.sample(list(VALID_CITIES), 2)

    date = None
    flight_class = None

    if random.random() < 0.5:
        date = random.choice(list(VALID_DATES))

    if intent == "book" and random.random() < 0.5:
        flight_class = random.choice(list(VALID_CLASSES))

    return Command(
        intent=intent,
        from_city=from_city,
        to_city=to_city,
        date=date,
        flight_class=flight_class,
    )
