"""
Beginner-friendly formatter to save patient datasets into JSONL files for Llama 3 training.
"""

import json
import random
from .schema import format_sample_for_llama3, get_system_prompt


def save_to_llama3_jsonl(samples, output_filepath, use_specifiers=True):
    """
    Takes a list of sample dictionaries and saves them into a Llama 3 JSONL file.
    The system prompt is chosen by use_specifiers (with or without the CHAT marker guide).
    
    Each line in the file is a JSON object with:
    {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
    """
    print("Writing", len(samples), "samples to JSONL file:", output_filepath)
    system_prompt = get_system_prompt(use_specifiers)
    
    with open(output_filepath, "w", encoding="utf-8") as file:
        for sample in samples:
            llama_record = format_sample_for_llama3(sample, system_prompt=system_prompt)
            json_line = json.dumps(llama_record, ensure_ascii=False)
            file.write(json_line + "\n")
            
    print("Finished saving JSONL dataset!")


def split_train_test(samples, train_ratio=0.8, seed=42):
    """
    Shuffles and splits a list of samples into train and test lists.
    Default: 80% train, 20% test.
    """
    # Make a shallow copy of samples and shuffle to ensure balanced distribution
    shuffled_samples = list(samples)
    random.seed(seed)
    random.shuffle(shuffled_samples)

    split_index = int(len(shuffled_samples) * train_ratio)
    train_samples = shuffled_samples[:split_index]
    test_samples = shuffled_samples[split_index:]
    
    # Count distribution
    train_dem = sum(1 for s in train_samples if s["label"] == "Dementia")
    train_ctl = sum(1 for s in train_samples if s["label"] == "Control")
    test_dem = sum(1 for s in test_samples if s["label"] == "Dementia")
    test_ctl = sum(1 for s in test_samples if s["label"] == "Control")

    print(f"Total samples: {len(samples)}")
    print(f"Training samples: {len(train_samples)} (Control: {train_ctl}, Dementia: {train_dem})")
    print(f"Testing samples : {len(test_samples)} (Control: {test_ctl}, Dementia: {test_dem})")
    
    return train_samples, test_samples
