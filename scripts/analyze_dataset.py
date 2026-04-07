import json
from collections import Counter
from dsl.grammar import parse


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def analyze_dataset(path):
    data = load_jsonl(path)

    commands = []
    intents = Counter()
    has_date = 0
    has_class = 0
    noisy = 0

    for sample in data:
        dsl = sample["output"]
        is_noisy = sample.get("is_noisy", False)

        try:
            cmd = parse(dsl)
        except Exception:
            print(f"⚠️  Skipping invalid DSL: {dsl}")
            continue  # skip invalid (shouldn't happen ideally)

        commands.append(dsl)
        intents[cmd.intent] += 1

        if cmd.date is not None:
            has_date += 1

        if cmd.flight_class is not None:
            has_class += 1

        if is_noisy:
            noisy += 1

    total = len(data)
    unique_commands = len(set(commands))

    print("📊 Dataset Analysis")
    print("=" * 40)

    print(f"Total samples: {total}")
    print(f"Unique commands: {unique_commands}")
    print(f"Unique command ratio: {unique_commands / total:.3f}")
    print()

    print("🧭 Intent Distribution:")
    for intent, count in intents.items():
        print(f"  {intent}: {count} ({count / total:.3%})")
    print()

    print("📅 Optional Fields:")
    print(f"  date present: {has_date} ({has_date / total:.3%})")
    print(f"  class present: {has_class} ({has_class / total:.3%})")
    print()

    print("🔊 Noise:")
    print(f"  noisy: {noisy} ({noisy / total:.3%})")
    print(f"  clean: {total - noisy} ({(total - noisy) / total:.3%})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True, help="Path to JSONL dataset")
    args = parser.parse_args()

    analyze_dataset(args.file)
