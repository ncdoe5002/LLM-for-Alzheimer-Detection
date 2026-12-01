"""
GPU-Optimized LoRA Fine-Tuning Script for Llama 3 on Dementia Speech Dataset.
- Uses exact 1:1 balanced class distribution (downsampling majority class).
- Input: picture scenario + patient transcript (with or without CHAT markers, see USE_SPECIFIERS).
- Output: one word, "Control" or "Dementia".
- Loss is computed only on the answer (prompt/completion split below).
"""

import os
import gc
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# Import our dataset loader utility
from src import load_shuffled_and_split, save_to_llama3_jsonl

# --- CONFIGURATION ---
MODEL_ID = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
SEED = 42
MAX_SEQ_LENGTH = 2048

# True  -> train on transcripts WITH CHAT markers   (saved to lora_model_with_specifiers)
# False -> train on transcripts WITHOUT CHAT markers (saved to lora_model_no_specifiers)
USE_SPECIFIERS = True

RUN_NAME = "with_specifiers" if USE_SPECIFIERS else "no_specifiers"
OUTPUT_DIR = f"lora_model_{RUN_NAME}"
DATA_DIR = os.path.join("my_dataset", RUN_NAME)
TRAIN_FILE = os.path.join(DATA_DIR, "llama3_train.jsonl")
VAL_FILE = os.path.join(DATA_DIR, "llama3_test.jsonl")


def prepare_dataset(force_rebuild=True):
    """
    1. Loads all sets with 1:1 class balancing.
    2. Shuffles the combined dataset.
    3. Splits into train and test sets.
    4. Removes CHAT markers if USE_SPECIFIERS is False.
    """
    if force_rebuild or not os.path.exists(TRAIN_FILE):
        print(f"Loading 1:1 balanced dataset, shuffling (seed={SEED}), and splitting into train/test...")
        train_samples, val_samples = load_shuffled_and_split(
            data_dir="data",
            train_ratio=0.8,
            balance_classes=True,
            seed=SEED,
            use_specifiers=USE_SPECIFIERS
        )
        os.makedirs(DATA_DIR, exist_ok=True)
        save_to_llama3_jsonl(train_samples, TRAIN_FILE, use_specifiers=USE_SPECIFIERS)
        save_to_llama3_jsonl(val_samples, VAL_FILE, use_specifiers=USE_SPECIFIERS)


def main():
    gc.collect()
    torch.cuda.empty_cache()

    print("==========================================================")
    print(" Starting QLoRA Fine-Tuning for Llama 3 (Control / Dementia)")
    print(" Model:", MODEL_ID)
    print(" Specifiers:", "WITH CHAT markers" if USE_SPECIFIERS else "WITHOUT CHAT markers")
    print(" Output folder:", OUTPUT_DIR)
    print(" Seed :", SEED)
    print(" CUDA Available:", torch.cuda.is_available())
    
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    
    if torch.cuda.is_available():
        print(" GPU Name:", torch.cuda.get_device_name(0))
        print(" Using Data Type:", "bfloat16" if use_bf16 else "float16")
    print("==========================================================")

    # 1. Prepare 1:1 Balanced Dataset
    prepare_dataset(force_rebuild=True)

    print("\n[Step 1] Loading JSONL Datasets...")
    dataset = load_dataset(
        "json",
        data_files={"train": TRAIN_FILE, "validation": VAL_FILE}
    )
    print("Train Dataset Size:", len(dataset["train"]))
    print("Validation Dataset Size:", len(dataset["validation"]))

    # Split each record into prompt (system + user) and completion (assistant).
    # SFTTrainer then computes the loss only on the completion (the label).
    def to_prompt_completion(example):
        msgs = example["messages"]
        return {"prompt": msgs[:2], "completion": msgs[2:]}

    dataset = dataset.map(to_prompt_completion, remove_columns=["messages"])

    # 2. Configure 4-Bit QLoRA Quantization
    print("\n[Step 2] Setting up 4-Bit QLoRA Quantization Config...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True
    )

    device_map = {"": 0} if torch.cuda.is_available() else "auto"

    # 3. Load Model & Tokenizer
    print("\n[Step 3] Loading Llama 3 Model and Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map=device_map,
        trust_remote_code=True
    )

    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    # 4. LoRA Parameters
    print("\n[Step 4] Setting up LoRA Adapters...")
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 5. Training Arguments
    print("\n[Step 5] Setting up Training Arguments...")
    training_args = SFTConfig(
        max_length=MAX_SEQ_LENGTH,
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        num_train_epochs=3,
        save_strategy="epoch",
        eval_strategy="epoch",
        fp16=not use_bf16,
        bf16=use_bf16,
        report_to="none",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        save_total_limit=1,
        seed=SEED,
        data_seed=SEED
    )

    # 6. Initialize SFTTrainer
    print("\n[Step 6] Setting up SFT Trainer with Prompt Loss Masking...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=training_args
    )

    # 7. Start Training!
    print("\n[Step 7] Starting Fine-Tuning...")
    trainer.train()

    gc.collect()
    torch.cuda.empty_cache()

    # 8. Save Fine-Tuned Model Weights
    print("\n[Step 8] Saving fine-tuned LoRA model weights to:", OUTPUT_DIR)
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nSUCCESS! Fine-tuning finished successfully.")
    print("Fine-tuned model weights saved in folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
