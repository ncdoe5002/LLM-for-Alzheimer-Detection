"""
Batch Inference Test: 5 Control vs 5 Dementia Samples.
Loads the fine-tuned model and runs inference + clinical reasoning for 10 holdout cases.
"""

import os
import gc
import re
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from src import load_shuffled_and_split
from src.schema import get_system_prompt, COOKIE_THEFT_PICTURE_CONTEXT, build_user_message

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
BASE_MODEL_ID = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
USE_SPECIFIERS = True

# Pick existing weights
if os.path.exists("lora_model_with_specifiers"):
    LORA_WEIGHTS_DIR = "lora_model_with_specifiers"
elif os.path.exists("lora_dementia_model"):
    LORA_WEIGHTS_DIR = "lora_dementia_model"
else:
    LORA_WEIGHTS_DIR = "lora_model_no_specifiers"

SYSTEM_PROMPT = get_system_prompt(use_specifiers=USE_SPECIFIERS)

REASONING_QUESTION = (
    "Provide a brief clinical screening summary. Explain which specific linguistic features "
    "(such as word choices, pauses, repetitions, grammatical correctness, or alignment with the scenario) "
    "support your assessment."
)


def extract_label(raw_output):
    text = raw_output.strip().lower()
    if "dementia" in text and "control" not in text:
        return "Dementia"
    if "control" in text and "dementia" not in text:
        return "Control"
    m = re.search(r'\b(control|dementia)\b', text)
    if m:
        return "Control" if m.group(1) == "control" else "Dementia"
    return raw_output.strip()[:15]


def ask_model(model, tokenizer, messages, max_new_tokens):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    new_tokens = output_tokens[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def select_5_and_5_samples(seed=None):
    print("Loading test split to select random 5 Control and 5 Dementia cases...")
    _, test_samples = load_shuffled_and_split(
        data_dir="data",
        train_ratio=0.8,
        balance_classes=True,
        seed=42,
        use_specifiers=USE_SPECIFIERS
    )

    all_controls = [s for s in test_samples if s["label"] == "Control"]
    all_dementias = [s for s in test_samples if s["label"] == "Dementia"]

    # Use specified seed for reproducibility, or system random if seed is None
    rng = random.Random(seed)
    controls = rng.sample(all_controls, min(5, len(all_controls)))
    dementias = rng.sample(all_dementias, min(5, len(all_dementias)))

    return controls, dementias


def main():
    gc.collect()
    torch.cuda.empty_cache()

    controls, dementias = select_5_and_5_samples()
    samples = controls + dementias

    print("==========================================================")
    print(" Batch Inference Test: 5 Control + 5 Dementia Cases")
    print(f" Total Samples : {len(samples)}")
    print(f" LoRA Weights   : {LORA_WEIGHTS_DIR}")
    print(f" Use Specifiers: {USE_SPECIFIERS}")
    print("==========================================================")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    device_map = {"": 0} if torch.cuda.is_available() else "auto"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True
    )

    print("\n[1/3] Loading Tokenizer & 4-bit Base Model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map=device_map,
        trust_remote_code=True
    )

    print(f"[2/3] Loading LoRA Adapter from {LORA_WEIGHTS_DIR}...")
    try:
        model = PeftModel.from_pretrained(base_model, LORA_WEIGHTS_DIR)
        print("LoRA adapter weights loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not load LoRA weights: {e}. Using base model.")
        model = base_model

    model.eval()

    print("\n[3/3] Running Inference on All 10 Samples...\n")

    results = []

    for idx, sample in enumerate(samples, 1):
        sample_id = sample.get("sample_id", f"sample_{idx}")
        expected = sample["label"]
        transcript = sample["transcript"]
        scenario = sample.get("scenario", COOKIE_THEFT_PICTURE_CONTEXT)

        # 1. Ask for 1-word diagnosis
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(transcript, scenario)}
        ]
        raw_pred = ask_model(model, tokenizer, messages, max_new_tokens=6)
        pred = extract_label(raw_pred)
        is_correct = (pred == expected)

        # 2. Ask for clinical reasoning
        messages.append({"role": "assistant", "content": raw_pred})
        messages.append({"role": "user", "content": REASONING_QUESTION})
        reasoning = ask_model(model, tokenizer, messages, max_new_tokens=220)

        results.append({
            "idx": idx,
            "sample_id": sample_id,
            "expected": expected,
            "predicted": pred,
            "correct": is_correct,
            "transcript": transcript,
            "reasoning": reasoning
        })

        status = "CORRECT [OK]" if is_correct else "WRONG [X]"
        print(f"[{idx}/10] {sample_id:<10} | Expected: {expected:<8} | Predicted: {pred:<8} | {status}")

    # Summary table
    print("\n" + "=" * 80)
    print(f"{'#':<3} | {'SAMPLE ID':<10} | {'ACTUAL':<10} | {'PREDICTED':<10} | {'STATUS':<10}")
    print("=" * 80)
    total_correct = sum(1 for r in results if r["correct"])
    for r in results:
        status = "PASS" if r["correct"] else "FAIL"
        print(f"{r['idx']:<3} | {r['sample_id']:<10} | {r['expected']:<10} | {r['predicted']:<10} | {status:<10}")

    print("=" * 80)
    print(f"Accuracy: {total_correct}/10 ({total_correct * 10.0:.1f}%)")
    print("=" * 80)

    # Detailed report for each sample
    print("\n" + "#" * 80)
    print(" DETAILED CLINICAL REPORTS FOR EACH SAMPLE")
    print("#" * 80)

    for r in results:
        print(f"\n--- [Sample #{r['idx']}] ID: {r['sample_id']} | Actual: {r['expected']} | Predicted: {r['predicted']} ---")
        print("Transcript snippet:")
        snippet = r["transcript"][:200].replace("\n", " ") + ("..." if len(r["transcript"]) > 200 else "")
        print(f"  \"{snippet}\"")
        print("Model Clinical Reasoning:")
        print(f"  {r['reasoning']}\n")

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

