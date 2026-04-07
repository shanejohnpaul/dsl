import random
import json
from pathlib import Path

from dsl.grammar import render
from data_gen.command_gen import sample_command
from data_gen.nl_gen import generate_nl
from data_gen.noise import apply_noise


def build_dataset(n_samples: int, noise_prob: float = 0.3):
    dataset = []
    seen = set()

    while len(dataset) < n_samples:
        cmd = sample_command()
        nl = generate_nl(cmd)
        nl, is_noisy = apply_noise(nl, noise_prob)
        dsl = render(cmd)

        key = (nl, dsl)
        if key in seen:
            continue

        seen.add(key)

        dataset.append({"input": nl, "output": dsl, "is_noisy": is_noisy})

    return dataset


def split_dataset(data, train=3000, val=300, test=300):
    random.shuffle(data)

    assert len(data) >= train + val + test

    train_set = data[:train]
    val_set = data[train : train + val]
    test_set = data[train + val : train + val + test]

    return train_set, val_set, test_set


def save_jsonl(data, path):
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


def generate_and_save_all(noise_prob: float = 0.3):
    total = 3600  # 3000 + 300 + 300

    data = build_dataset(total, noise_prob=noise_prob)

    train, val, test = split_dataset(data)

    Path("data").mkdir(exist_ok=True)

    save_jsonl(train, "data/train.jsonl")
    save_jsonl(val, "data/val.jsonl")
    save_jsonl(test, "data/test.jsonl")

    print("Dataset generated and saved to /data")
