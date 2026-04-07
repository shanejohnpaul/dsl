# DSL to NL Fine-Tuning Pipeline

## Project Structure

- `data/`: Training, validation, and test datasets in JSONL format.
- `data_gen/`: Scripts for generating DSL commands, NL variations, and noisy data.
- `dsl/`: DSL grammar definitions and parsing utilities.
- `evaluation/`: Evaluation scripts with custom metrics.
- `outputs/`: Model checkpoints and final trained model.
- `scripts/`: Utility scripts for data analysis and generation.
- `training/`: Training and inference scripts.

---

- `write_up.md`: Contains the write up

## Setup

1. **Clone the repository** (if applicable) and navigate to the project directory.

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

   Required packages:
   - torch==2.10.0
   - transformers==5.5.0
   - datasets==4.0.0
   - matplotlib==3.10.0
   - peft==0.18.1
   - tqdm==4.67.3

## Usage

### 1. Generate Data

Generate the training, validation, and test datasets:

```bash
python -m scripts.generate_data
```

This creates JSONL files in the `data/` directory with DSL commands, NL inputs, and noisy variations.

### 2. Train the Model

Fine-tune the Qwen model using LoRA:

```bash
python -m training.train
```

- Model: Qwen/Qwen3.5-0.8B
- Output directory: `outputs/`
- Checkpoints are saved periodically.
- Resumes from checkpoints

### 3. Evaluate the Model

Run evaluation on the test set:

```bash
python -m evaluation.evaluate
```

This loads the final model from `outputs/final_model` and computes metrics like exact match, slot accuracy, and syntax validity.

### 4. Run Inference

Interact with the trained model for DSL generation:

```bash
python -m training.inference
```

Enter natural language commands, and the model will output the corresponding DSL command.

## Data Format

Each sample in the JSONL files has the following structure:

```json
{
  "input": "Book a flight from Berlin to Rome",
  "output": "CMD(book,from=berlin,to=rome)",
  "is_noisy": false
}
```

## Evaluation Metrics

- **Exact Match**: String equality between predicted and ground-truth DSL.
- **Slot Accuracy**: Accuracy of individual slots (e.g., from/to cities) even if formatting differs.
- **Syntax Valid Rate**: Percentage of predictions that parse correctly according to the DSL grammar.
