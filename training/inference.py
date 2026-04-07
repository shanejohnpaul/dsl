import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

SYSTEM_PROMPT = "You are a system that converts natural language into a DSL command. " "Output ONLY the DSL string. No explanation."

MODEL_PATH = "outputs/final_model"

# Load model + tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, device_map="auto")


def generate_dsl(nl_text, max_new_tokens=64):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": nl_text},
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return output_text.strip()


# Quick interactive test
if __name__ == "__main__":
    while True:
        nl = input("Enter NL command (or 'quit'): ")
        if nl.lower() == "quit":
            break
        print("DSL:", generate_dsl(nl))
