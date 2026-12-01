"""
train.py - Fine-tune Llama 3.2 3B with LoRA on the Cookie Theft transcripts.

Run on Colab (GPU):   !python train.py
Takes about 20-40 minutes on a free T4 GPU.

Steps:
    1. Read the transcripts from data/00 (Control) and data/01 (Dementia)
    2. Balance the classes 1:1, shuffle, split 80% train / 20% test
    3. Train a LoRA adapter (only a small part of the model is trained)
    4. Save it to the folder  lora_model/
    5. Test it on the 20% test set and print the accuracy
"""

import os
import random

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

from prompts import SYSTEM_PROMPT, COOKIE_THEFT_SCENARIO, build_user_message

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
BASE_MODEL_ID = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
DATA_FOLDER = "data"
OUTPUT_FOLDER = "lora_model"      # server.py loads the model from here
SEED = 42
TRAIN_RATIO = 0.8
EPOCHS = 3


# ============================================================
# STEP 1 + 2 - Load, balance, shuffle and split the data
# ============================================================

def load_transcripts():
    """Returns a list like [{"transcript": "...", "label": "Control"}, ...]"""
    samples = []
    for folder, label in [("00", "Control"), ("01", "Dementia")]:
        folder_path = os.path.join(DATA_FOLDER, folder)
        for file_name in sorted(os.listdir(folder_path)):
            if file_name.endswith(".txt"):
                with open(os.path.join(folder_path, file_name), encoding="utf-8", errors="ignore") as f:
                    text = f.read().strip()
                if text:
                    samples.append({"transcript": text, "label": label})
    return samples


def balance_and_split(samples):
    control = [s for s in samples if s["label"] == "Control"]
    dementia = [s for s in samples if s["label"] == "Dementia"]

    # Use the same number of each class (1:1), so the model is not biased
    smallest = min(len(control), len(dementia))
    random.seed(SEED)
    control = random.sample(control, smallest)
    dementia = random.sample(dementia, smallest)

    everything = control + dementia
    random.seed(SEED)
    random.shuffle(everything)

    split_at = int(len(everything) * TRAIN_RATIO)
    return everything[:split_at], everything[split_at:]


def to_training_format(samples):
    """
    Each example = a PROMPT (system + user message) and a COMPLETION (the one-word answer).
    The trainer only learns from the completion part.
    """
    rows = []
    for s in samples:
        rows.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(s["transcript"], COOKIE_THEFT_SCENARIO)},
            ],
            "completion": [{"role": "assistant", "content": s["label"]}],
        })
    return Dataset.from_list(rows)


# ============================================================
# STEP 5 - Test the model
# ============================================================

def evaluate(model, tokenizer, test_samples):
    model.eval()
    model.config.use_cache = True
    correct = 0
    for number, s in enumerate(test_samples, start=1):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(s["transcript"], COOKIE_THEFT_SCENARIO)},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=5, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        answer = tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        prediction = "Dementia" if "dementia" in answer.lower() else "Control"
        if prediction == s["label"]:
            correct += 1
        print(f"  {number}/{len(test_samples)}  true={s['label']:<9} predicted={prediction}")
    return correct / len(test_samples)


# ============================================================
# MAIN
# ============================================================

def main():
    if not torch.cuda.is_available():
        print("No GPU found! In Colab: Runtime -> Change runtime type -> T4 GPU")
        return
    print("GPU:", torch.cuda.get_device_name(0))

    # ---- Data ----
    print("\n[1] Loading transcripts...")
    samples = load_transcripts()
    train_samples, test_samples = balance_and_split(samples)
    print(f"Loaded {len(samples)} transcripts -> train: {len(train_samples)}, test: {len(test_samples)}")

    train_data = to_training_format(train_samples)
    test_data = to_training_format(test_samples)

    # ---- Model ----
    print("\n[2] Loading the base model (4-bit)...")
    use_bf16 = torch.cuda.is_bf16_supported()       # T4 = False, A100 = True
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=compute_dtype,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model)

    # ---- LoRA: small extra layers that we train ----
    print("\n[3] Adding LoRA adapters...")
    model = get_peft_model(model, LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    # ---- Training ----
    print("\n[4] Training...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=test_data,
        processing_class=tokenizer,
        args=SFTConfig(
            output_dir="training_checkpoints",
            max_length=2048,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            num_train_epochs=EPOCHS,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="no",
            fp16=not use_bf16,
            bf16=use_bf16,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            report_to="none",
            seed=SEED,
        ),
    )
    trainer.train()

    # ---- Save ----
    print(f"\n[5] Saving the LoRA adapter to '{OUTPUT_FOLDER}/'")
    trainer.model.save_pretrained(OUTPUT_FOLDER)
    tokenizer.save_pretrained(OUTPUT_FOLDER)

    # ---- Test ----
    print("\n[6] Testing on the test set...")
    accuracy = evaluate(trainer.model, tokenizer, test_samples)
    print(f"\nTest accuracy: {accuracy:.1%}")
    print("\nDONE! Now start the server with:  !python server.py YOUR_NGROK_TOKEN")


if __name__ == "__main__":
    main()
