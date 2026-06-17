import os
import sys
import traceback
from pathlib import Path

# ── Hardcoded paths ────────────────────────────────────────────────────────────
HOME               = Path.home()
DATASET_PATH       = HOME / "Downloads/Projects/Prototypes/Developing/blender_training_data.jsonl"
CRASH_LOG_DIR      = HOME / "Downloads/Projects/Prototypes/Failed"
OUTPUT_DIR         = HOME / "Downloads/Projects/Prototypes/Ready And Working"

# ── Validate dataset exists before importing heavy deps ───────────────────────
if not DATASET_PATH.exists():
    print(f"[ERROR] Dataset not found: {DATASET_PATH}")
    sys.exit(1)

# ── Imports ────────────────────────────────────────────────────────────────────
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# ── Model config ───────────────────────────────────────────────────────────────
MODEL_ID      = "Qwen/Qwen2.5-Coder-7B-Instruct"
MAX_SEQ_LEN   = 2048
LORA_RANK     = 16
TARGET_MODS   = ["q_proj", "k_proj", "v_proj", "o_proj"]

# ── Load model + tokenizer via Unsloth (4-bit QLoRA) ──────────────────────────
print(f"[INFO] Loading model: {MODEL_ID}")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name      = MODEL_ID,
    max_seq_length  = MAX_SEQ_LEN,
    dtype           = None,   # auto-detect
    load_in_4bit    = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r                   = LORA_RANK,
    target_modules      = TARGET_MODS,
    lora_alpha          = 16,
    lora_dropout        = 0,
    bias                = "none",
    use_gradient_checkpointing = "unsloth",
    random_state        = 42,
)

# ── Load dataset ───────────────────────────────────────────────────────────────
print(f"[INFO] Loading dataset: {DATASET_PATH}")
dataset = load_dataset("json", data_files=str(DATASET_PATH), split="train")
print(f"[INFO] Dataset rows: {len(dataset)}")

# ── Format each row into a chat prompt ────────────────────────────────────────
def format_row(row):
    messages = row.get("messages", [])
    text = tokenizer.apply_chat_template(
        messages,
        tokenize    = False,
        add_generation_prompt = False,
    )
    return {"text": text}

dataset = dataset.map(format_row, remove_columns=dataset.column_names)

# ── Training arguments ─────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir                  = str(OUTPUT_DIR / "checkpoints"),
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 4,
    warmup_steps                = 5,
    max_steps                   = 60,
    learning_rate               = 2e-4,
    fp16                        = True,
    logging_steps               = 5,
    optim                       = "adamw_8bit",
    weight_decay                = 0.01,
    lr_scheduler_type           = "linear",
    seed                        = 42,
    report_to                   = "none",
)

# ── Trainer ────────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model           = model,
    tokenizer       = tokenizer,
    train_dataset   = dataset,
    dataset_text_field = "text",
    max_seq_length  = MAX_SEQ_LEN,
    dataset_num_proc= 2,
    args            = training_args,
)

# ── Train ──────────────────────────────────────────────────────────────────────
print("[INFO] Starting training …")
try:
    trainer.train()

except Exception as exc:
    CRASH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    crash_log_path = CRASH_LOG_DIR / "crash_log.txt"
    with open(crash_log_path, "w", encoding="utf-8") as f:
        f.write("=== Blender Agent Training Crash Log ===\n\n")
        f.write(f"Model       : {MODEL_ID}\n")
        f.write(f"Dataset     : {DATASET_PATH}\n")
        f.write(f"Max steps   : {training_args.max_steps}\n")
        f.write(f"LoRA rank   : {LORA_RANK}\n\n")
        f.write("--- Exception ---\n")
        f.write(f"{type(exc).__name__}: {exc}\n\n")
        f.write("--- Full Traceback ---\n")
        f.write(traceback.format_exc())
    print(f"[ERROR] Training failed. Crash log saved to: {crash_log_path}")
    sys.exit(1)

# ── Save merged model ──────────────────────────────────────────────────────────
print(f"[INFO] Training complete. Saving merged model to: {OUTPUT_DIR}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model.save_pretrained_merged(
    str(OUTPUT_DIR),
    tokenizer,
    save_method = "merged_16bit",
)

print(f"[SUCCESS] Model saved to: {OUTPUT_DIR}")
