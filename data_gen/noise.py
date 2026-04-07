import random
import string

# ======================
# 1. Protected tokens
# ======================
PROTECTED = {
    # dates
    "today",
    "tomorrow",
    "monday",
    # cities
    "berlin",
    "paris",
    "london",
    "rome",
    # class
    "economy",
    "business",
    # structure
    "from",
    "to",
    # intent (book)
    "book",
    "reserve",
    "get",
    "arrange",
    "find",
    "schedule",
    # intent (cancel)
    "cancel",
    "call off",
    "remove",
    "delete",
    "abort",
    "stop",
    # intent (status)
    "status",
    "update",
    "going",
    "happening",
    "know",
}

FILLERS = ["uh", "please", "hey", "actually", "so", "like", "um", "just"]

# ======================
# 2. Keyboard neighbors
# ======================
KEYBOARD_NEIGHBORS = {
    "a": "sqwz",
    "b": "vghn",
    "c": "xdfv",
    "e": "rwsd",
    "f": "rtgcd",
    "g": "ytfhv",
    "h": "yugbj",
    "i": "uojk",
    "k": "iolmj",
    "l": "opk",
    "m": "njk",
    "n": "bhjm",
    "o": "ipkl",
    "p": "ol",
    "r": "etdf",
    "s": "awedxz",
    "t": "ryfg",
    "u": "yihj",
    "w": "qase",
    "y": "tugh",
}


# ======================
# 3. Helpers
# ======================
def normalize(word: str) -> str:
    """Lowercase + strip punctuation."""
    return word.lower().strip(string.punctuation)


def is_protected(word: str) -> bool:
    return normalize(word) in PROTECTED


def inject_typo_word(word: str) -> str:
    """Apply one typo to a single word."""
    if len(word) < 3:
        return word

    typo_type = random.choice(["transpose", "substitute", "delete", "insert"])

    if typo_type == "transpose" and len(word) >= 2:
        i = random.randint(0, len(word) - 2)
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]

    i = random.randint(0, len(word) - 1)

    if typo_type == "delete":
        return word[:i] + word[i + 1 :]

    if typo_type == "substitute":
        c = word[i].lower()
        neighbors = KEYBOARD_NEIGHBORS.get(c, "")
        if neighbors:
            return word[:i] + random.choice(neighbors) + word[i + 1 :]
        return word

    if typo_type == "insert":
        c = word[i].lower()
        neighbors = KEYBOARD_NEIGHBORS.get(c, "abcde")
        return word[:i] + random.choice(neighbors) + word[i:]

    return word


# ======================
# 4. Noise functions
# ======================
def inject_typo(text: str) -> str:
    """
    Apply typos to 1-5 words.
    Protected words are upweighted to induce more noise (important for robustness).
    """
    words = text.split()
    candidates = [i for i, w in enumerate(words) if len(w) >= 3]

    if not candidates:
        return text

    # upweight protected words
    weights = [3 if is_protected(words[i]) else 1 for i in candidates]

    num_typos = random.choice([1, 1, 1, 2, 2, 3, 4, 5])  # mostly 1

    for _ in range(num_typos):
        wi = random.choices(candidates, weights=weights, k=1)[0]
        words[wi] = inject_typo_word(words[wi])

    return " ".join(words)


def drop_word(text: str) -> str:
    """Drop a random non-protected word."""
    words = text.split()
    droppable = [i for i, w in enumerate(words) if not is_protected(w)]

    if not droppable:
        return text

    i = random.choice(droppable)
    return " ".join(words[:i] + words[i + 1 :])


def add_filler(text: str) -> str:
    """Insert filler word (not at position 0)."""
    words = text.split()
    if len(words) < 2:
        return text

    i = random.randint(1, len(words))
    words.insert(i, random.choice(FILLERS))
    return " ".join(words)


def random_case(text: str) -> str:
    """Apply casing noise: either forget to capitalize first word, or randomly uppercase a non-protected word."""
    words = text.split()

    if random.random() < 0.6:
        words[0] = words[0].lower()
    else:
        candidates = [i for i, w in enumerate(words) if not is_protected(w)]
        if candidates:
            i = random.choice(candidates)
            words[i] = words[i].upper()

    return " ".join(words)


# ======================
# 5. Apply noise
# ======================
NOISE_FUNCS = [inject_typo, drop_word, add_filler, random_case]


def apply_noise(text: str, noise_prob: float = 0.3) -> tuple[str, bool]:
    """
    Apply 1-4 random noise functions with probability.
    More realistic than independent stacking.
    """
    if random.random() > noise_prob:
        return text, False

    num_noises = random.choice([1, 1, 2, 3, 4])
    noise_fns = random.sample(NOISE_FUNCS, k=num_noises)

    for fn in noise_fns:
        text = fn(text)

    return text, True


# ======================
# 6. Debug test
# ======================
if __name__ == "__main__":
    samples = [
        "book me a flight from berlin to paris tomorrow in economy",
        "what is the status of my london to rome flight",
        "cancel my flight from rome to berlin today",
        "I want to fly from paris to london on monday",
    ]

    random.seed(42)

    for text in samples:
        noised, was_noised = apply_noise(text, noise_prob=0.7)
        flag = "[noised]" if was_noised else "[clean]"
        print(f"original : {text}")
        print(f"{flag}   : {noised}")
        print()
