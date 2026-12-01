"""
Beginner-friendly script to test the fine-tuned Llama 3 LoRA model.

1. Gives the model the scenario + patient transcript -> one word (Control / Dementia)
2. Then asks "Why?" as a follow-up                   -> model explains its reasoning

Usage:
    python test_inference.py                                     (built-in example + Cookie Theft scenario)
    python test_inference.py data/00/002-0.txt                   (transcript file + Cookie Theft scenario)
    python test_inference.py data/00/002-0.txt my_scenario.txt   (transcript file + your own scenario file)
"""

import os
import sys
import gc
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from src.schema import get_system_prompt, COOKIE_THEFT_PICTURE_CONTEXT, build_user_message
from src.loader import remove_chat_markers

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
BASE_MODEL_ID = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"

# True  -> test model trained WITH CHAT markers   (lora_model_with_specifiers)
# False -> test model trained WITHOUT CHAT markers (lora_model_no_specifiers)
USE_SPECIFIERS = True

RUN_NAME = "with_specifiers" if USE_SPECIFIERS else "no_specifiers"
LORA_WEIGHTS_DIR = f"lora_model_{RUN_NAME}"
SYSTEM_PROMPT = get_system_prompt(USE_SPECIFIERS)

WHY_QUESTION = (
    "Provide a clinical screening analysis. Explain how the patient's linguistic features "
    "(such as speech cohesiveness, word correctness, grammar, and alignment with the picture scenario) "
    "support your assessment."
)

# Default sample speech if no file is provided
DEFAULT_PATIENT_SPEECH = (
    "the mother is wiping dishes and the water is running on the floor . "
    "a boy is tryin(g) to get cookies out of a jar and he's about to tip over on a stool . "
    "the little girl is reacting to his falling . the window is open and the curtains are blowing ."
)


def read_text_file(file_path):
    """
    Reads a text file and returns its contents.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def load_inputs():
    """
    Returns (transcript, scenario) from the command line.
    If no scenario file is given, the Cookie Theft scenario is used.
    """
    transcript = DEFAULT_PATIENT_SPEECH
    scenario = COOKIE_THEFT_PICTURE_CONTEXT

    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        print(f"Loading patient speech from file: {sys.argv[1]}")
        transcript = read_text_file(sys.argv[1])

    if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
        print(f"Loading scenario from file: {sys.argv[2]}")
        scenario = read_text_file(sys.argv[2])

    if not USE_SPECIFIERS:
        transcript = remove_chat_markers(transcript)
    return transcript, scenario


def ask_model(model, tokenizer, messages, max_new_tokens):
    """
    Sends the chat messages to the model and returns its reply as text.
    """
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


def main():
    gc.collect()
    torch.cuda.empty_cache()

    print("==========================================================")
    print(" Llama 3 Dementia Detection Test")
    print(f" Mode: {'WITH CHAT Specifiers' if USE_SPECIFIERS else 'WITHOUT CHAT Specifiers'}")
    print(f" Adapter Directory: {LORA_WEIGHTS_DIR}")
    print("==========================================================")

    patient_speech, scenario = load_inputs()

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    device_map = {"": 0} if torch.cuda.is_available() else "auto"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True
    )

    print("\n[1] Loading Tokenizer and Base Model...")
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

    try:
        print("\n[2] Loading Fine-Tuned LoRA Adapter Weights from:", LORA_WEIGHTS_DIR)
        model = PeftModel.from_pretrained(base_model, LORA_WEIGHTS_DIR)
        print("LoRA weights loaded successfully!")
    except Exception as e:
        print(f"\n[Warning] Could not load LoRA weights: {e}. Using Base Model.")
        model = base_model

    model.eval()

    # Step A: give the model the scenario + transcript -> one-word answer
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(patient_speech, scenario)}
    ]
    print("\n[3] Classifying Patient Speech...")
    label = ask_model(model, tokenizer, messages, max_new_tokens=5)

    # Step B: ask "why?" as a follow-up question -> reasoning
    messages.append({"role": "assistant", "content": label})
    messages.append({"role": "user", "content": WHY_QUESTION})
    print("[4] Asking the model to explain its reasoning...")
    reasoning = ask_model(model, tokenizer, messages, max_new_tokens=300)

    print("\n==========================================================")
    print(" SCENARIO:", scenario)
    print("----------------------------------------------------------")
    print(" PATIENT TRANSCRIPT:")
    print("----------------------------------------------------------")
    print(patient_speech)
    print("==========================================================")
    print(" PREDICTION:", label)
    print("----------------------------------------------------------")
    print(" REASONING:")
    print(reasoning)
    print("==========================================================")

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
