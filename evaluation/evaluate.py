import json
from dsl.grammar import exact_match, slot_accuracy, syntax_valid_rate, parse
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from tqdm import tqdm

# =========================
# 1. Load test dataset
# =========================
with open("data/test.jsonl", "r", encoding="utf-8") as f:
    test_data = [json.loads(line) for line in f]

inputs = [sample["input"] for sample in test_data]
gts = [sample["output"] for sample in test_data]

# =========================
# 2. Load model & tokenizer
# =========================
model_name = "outputs/final_model"
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

SYSTEM_PROMPT = "You are a system that converts natural language into a DSL command. " "Output ONLY the DSL string. No explanation."


# =========================
# 3. DSL extraction helper
# =========================
def extract_dsl(pred: str) -> str:
    """Extract the DSL command from model output."""
    lines = pred.strip().splitlines()
    for line in reversed(lines):
        line = line.strip()
        if line.startswith("CMD("):
            return line
    return pred.strip()


# =========================
# 4. Generate predictions
# =========================
preds = []
print("Generating predictions...")
for text in tqdm(inputs, desc="Evaluating", unit="sample"):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs_tok = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs_tok,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    raw_pred = tokenizer.decode(output[0], skip_special_tokens=True)
    pred = extract_dsl(raw_pred)
    preds.append(pred)

# =========================
# 5. Compute metrics
# =========================
em = exact_match(preds, gts)
svr = syntax_valid_rate(preds)
slot_acc = slot_accuracy(preds, gts)

print(f"\nExact Match (EM): {em:.3f}")
print(f"Syntax Valid Rate (SVR): {svr:.3f}")
print(f"Slot Accuracy: {slot_acc:.3f}")

# =========================
# 6. Per-slot analysis
# =========================
slots = ["intent", "from_city", "to_city", "date", "flight_class"]
slot_correct = {s: 0 for s in slots}
slot_total = {s: 0 for s in slots}

for p, g in zip(preds, gts):
    try:
        p_cmd = parse(p)
        g_cmd = parse(g)
        for s in slots:
            slot_total[s] += 1
            if getattr(p_cmd, s) == getattr(g_cmd, s):
                slot_correct[s] += 1
    except Exception:
        for s in slots:
            slot_total[s] += 1  # count all as incorrect

print("\nPer-slot Accuracy:")
for s in slots:
    acc = slot_correct[s] / slot_total[s]
    print(f"  {s}: {acc:.3f}")

# =========================
# 7. Examples
# =========================
good_examples = [{"input": i, "pred": p, "gt": g} for i, p, g in zip(inputs, preds, gts) if p == g][:20]

fail_examples = [{"input": i, "pred": p, "gt": g} for i, p, g in zip(inputs, preds, gts) if p != g][:20]

print("\n✅ Good Examples:")
for ex in good_examples:
    print(ex)

print("\n❌ Failure Examples:")
for ex in fail_examples:
    print(ex)
