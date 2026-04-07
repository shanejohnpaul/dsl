import json
from datasets import Dataset
import torch
import matplotlib.pyplot as plt

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)

from transformers.trainer_utils import get_last_checkpoint

from peft import LoraConfig, get_peft_model

output_dir = "./outputs"


# =========================
# 1. Load Dataset
# =========================
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


train_data = load_jsonl("data/train.jsonl")
val_data = load_jsonl("data/val.jsonl")

train_dataset = Dataset.from_list(train_data)
val_dataset = Dataset.from_list(val_data)


# =========================
# 2. Load Tokenizer + Model (QLoRA)
# =========================
model_name = "Qwen/Qwen3.5-0.8B"

tokenizer = AutoTokenizer.from_pretrained(model_name)

# For quantized LoRA
# from transformers import BitsAndBytesConfig

# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_compute_dtype=torch.float16,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
# )

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
    # quantization_config=bnb_config,
    device_map="auto",
)

# Primary device
device = next(model.parameters()).device
print(f"🚀 Model is running on: {device}")

# CUDA details (if available)
if torch.cuda.is_available():
    print(f"🔥 GPU: {torch.cuda.get_device_name(0)}")
    print(f"💾 VRAM: {round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)} GB")
else:
    print("⚠️ Running on CPU")

# =========================
# 3. LoRA Config
# =========================
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)


# =========================
# 4. Tokenization with Proper Masking
# =========================
SYSTEM_PROMPT = "You are a system that converts natural language into a DSL command. " "Output ONLY the DSL string. No explanation."


def tokenize(example):
    # Full conversation (with answer)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]

    full = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    # Prompt ONLY (no assistant answer)
    prompt_messages = messages[:-1]

    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
    )

    input_ids = full["input_ids"]
    labels = input_ids.copy()

    # Mask everything except assistant tokens
    prompt_len = len(prompt["input_ids"])
    labels[:prompt_len] = [-100] * prompt_len

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": full["attention_mask"],
    }


train_dataset = train_dataset.map(tokenize, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(tokenize, remove_columns=val_dataset.column_names)


# =========================
# 5. Training Setup
# =========================
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=2e-4,
    logging_steps=20,
    eval_steps=20,
    save_steps=20,
    eval_strategy="steps",
    save_strategy="steps",
    fp16=True,
    report_to="none",
)


data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
)


# =========================
# 6. Trainer
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
)


# =========================
# 7. Train
# =========================
checkpoint = get_last_checkpoint(output_dir)
if checkpoint:
    print(f"Resuming from checkpoint: {checkpoint}")
else:
    print("Starting training from scratch")

trainer.train(resume_from_checkpoint=checkpoint)


# =========================
# 8. Save
# =========================
model.save_pretrained("./outputs/final_model")
tokenizer.save_pretrained("./outputs/final_model")


# =========================
# 9. Plot Loss Curve
# =========================
log_history = trainer.state.log_history

train_losses = []
eval_losses = []
steps = []

for entry in log_history:
    if "loss" in entry:
        train_losses.append(entry["loss"])
        steps.append(entry["step"])
    if "eval_loss" in entry:
        eval_losses.append(entry["eval_loss"])

print(train_losses)
print(eval_losses)

# Plot
plt.figure()
plt.plot(train_losses, label="Train Loss")
if eval_losses:
    plt.plot(eval_losses, label="Eval Loss")

plt.xlabel("Steps")
plt.ylabel("Loss")
plt.title("Training & Evaluation Loss Curve")
plt.legend()
plt.grid()

plt.savefig("./outputs/loss_curve.png")
plt.show()
