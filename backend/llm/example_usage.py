"""
Beginner-Friendly Dataset Pipeline:
1. Loads patient transcript .txt files from data/00 (Control) and data/01 (Dementia).
2. Splits dataset into Train and Test sets.
3. Exports Llama 3 ChatML JSONL dataset files for LoRA fine-tuning.
"""

import os
import json
from src import (
    load_patient_txt_dataset,
    save_to_llama3_jsonl,
    split_train_test
)

SEED = 42


def main():
    print("==========================================================")
    print(" Cookie Theft Dementia Dataset Processing")
    print(f" Shuffle Seed: {SEED}")
    print("==========================================================")

    # 1. Load patient transcript .txt files from data/ folder
    print("\n[Step 1] Loading patient .txt transcripts from 'data/' folder...")
    samples = load_patient_txt_dataset(data_dir="data")

    if len(samples) == 0:
        print("No .txt files found in 'data/'. Please ensure data/00 and data/01 exist.")
        return

    # Count Dementia vs Control
    dementia_count = 0
    control_count = 0
    for sample in samples:
        if sample["label"] == "Dementia":
            dementia_count += 1
        elif sample["label"] == "Control":
            control_count += 1

    print(f"Total Loaded: {len(samples)} samples | Dementia: {dementia_count} | Control: {control_count}")

    # Display preview of first sample
    print("\n--- Example Sample Preview ---")
    print("Sample ID:", samples[0]["sample_id"])
    print("Label    :", samples[0]["label"])
    print("Transcript:\n", samples[0]["transcript"][:180], "...")

    # 2. Split dataset into Training (80%) and Testing (20%) sets
    print("\n[Step 2] Splitting dataset into train and test sets...")
    train_samples, test_samples = split_train_test(samples, train_ratio=0.8, seed=SEED)

    # 3. Export to Llama 3 ChatML JSONL files
    print("\n[Step 3] Exporting Llama 3 JSONL files for LoRA training...")
    output_dir = "my_dataset"
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "llama3_train.jsonl")
    test_path = os.path.join(output_dir, "llama3_test.jsonl")

    save_to_llama3_jsonl(train_samples, train_path)
    save_to_llama3_jsonl(test_samples, test_path)

    # Display an example of the formatted Llama 3 record
    print("\n[Step 4] Example Formatted Llama 3 Record:")
    print("----------------------------------------------------------")
    with open(train_path, "r", encoding="utf-8") as f:
        first_line = f.readline()
        record_dict = json.loads(first_line)
        print(json.dumps(record_dict, indent=2))

    print("\nSUCCESS! Your Llama 3 training dataset is ready at:", train_path)


if __name__ == "__main__":
    main()
