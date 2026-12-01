"""
Beginner-friendly text dataset loader.
Reads patient speech .txt files from data/00 (Control) and data/01 (Dementia).
Provides 1:1 balanced class sampling. CHAT markers can be removed at runtime
(use_specifiers=False) to train a plain-text model.
"""

import os
import re
import random
from .schema import create_sample


def remove_chat_markers(text):
    """
    Converts a CHAT / DementiaBank transcript into plain text, like raw speech-to-text output.

    The real spoken words are KEPT (repetitions, self-corrections, fillers, word fragments).
    Only the annotation symbols are removed.

    Example:
        "she's [//] he's &-uh gonna fall . [+ gram] 93324_101191"
        -> "she's he's uh gonna fall."
    """
    # Speaker IDs: drop interviewer lines (*INV:), keep patient speech (*PAR:)
    lines = [line for line in text.splitlines() if not line.strip().startswith("*INV:")]
    text = "\n".join(lines)
    text = re.sub(r"^\s*\*PAR:", " ", text, flags=re.MULTILINE)

    text = re.sub(r"\d+_\d+", " ", text)             # audio timestamps: 1200_3400
    text = re.sub(r"\[[^\]]*\]", " ", text)          # all [ ] codes: [/] [//] [+ gram] [* s:r] [+ exc]
    text = re.sub(r"&[=*]\S+", " ", text)            # sounds / interviewer: &=laughs &*INV:okay
    text = re.sub(r"&-(\S+)", r"\1", text)           # fillers: &-uh -> uh
    text = re.sub(r"&\+(\S+)", r"\1-", text)         # word fragments: &+roo -> roo-
    text = re.sub(r"&(\w+)", r"\1", text)            # fillers without dash: &uh -> uh
    text = re.sub(r"\(\.+\)", " ", text)             # pauses: (.) (..) (...)
    text = re.sub(r"(?<!\S)\+\S*", " ", text)        # utterance codes: +... +/. +< +"
    text = re.sub(r"\((\w+)\)", r"\1", text)         # missing sounds: washin(g) -> washing
    text = re.sub(r"\bxx+\b", " ", text)             # unintelligible speech: xxx
    text = re.sub(r"@\w+", "", text)                 # word-form codes: shh@o -> shh
    text = text.replace("<", " ").replace(">", " ")  # scope markers
    text = text.replace("_", " ")                    # you_know -> you know

    # Keep only lines that still contain words, then join them into one paragraph
    lines = [line.strip() for line in text.splitlines() if re.search(r"[a-zA-Z]", line)]
    text = " ".join(lines)

    text = re.sub(r"\s+([.,?!])", r"\1", text)       # "falling ." -> "falling."
    return " ".join(text.split())


def load_patient_txt_dataset(data_dir="data"):
    """
    Reads patient transcript .txt files directly (transcripts are kept unchanged, with CHAT markers):
    - data/00/ -> Control
    - data/01/ -> Dementia
    """
    samples = []
    
    categories = [
        ("00", "Control"),
        ("01", "Dementia")
    ]
    
    control_count = 0
    dementia_count = 0
    
    for folder_name, label in categories:
        folder_path = os.path.join(data_dir, folder_name)
        if not os.path.isdir(folder_path):
            print(f"Directory not found: {folder_path}")
            continue
            
        for file in sorted(os.listdir(folder_path)):
            if file.endswith(".txt"):
                file_path = os.path.join(folder_path, file)
                sample_id = os.path.splitext(file)[0]
                
                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        transcript = f.read().strip()
                        
                    if transcript:
                        samples.append(create_sample(sample_id, transcript, label))
                        if label == "Control":
                            control_count += 1
                        else:
                            dementia_count += 1
                except Exception as error:
                    print(f"Could not read {file_path}: {error}")
                    
    print(f"Loaded from '{data_dir}': Total {len(samples)} (Control: {control_count}, Dementia: {dementia_count})")
    return samples


def remove_markers_from_samples(samples):
    """
    Returns a copy of the samples with CHAT markers removed from every transcript.
    """
    cleaned = []
    for sample in samples:
        new_sample = dict(sample)
        new_sample["transcript"] = remove_chat_markers(sample["transcript"])
        cleaned.append(new_sample)
    return cleaned


def load_shuffled_and_split(data_dir="data", train_ratio=0.8, balance_classes=True, seed=42, use_specifiers=True):
    """
    1. Loads all sets together.
    2. Applies exact 1:1 class balancing (downsampling majority class).
    3. Shuffles the balanced dataset.
    4. Splits into train and test sets.
    5. If use_specifiers is False, removes CHAT markers from the transcripts.
       (Done AFTER the split, so both model types get exactly the same patients.)
    """
    all_samples = load_patient_txt_dataset(data_dir=data_dir)
    
    control_samples = [s for s in all_samples if s["label"] == "Control"]
    dementia_samples = [s for s in all_samples if s["label"] == "Dementia"]

    # 1:1 Class Balancing
    if balance_classes:
        min_count = min(len(control_samples), len(dementia_samples))
        random.seed(seed)
        control_samples = random.sample(control_samples, min_count)
        dementia_samples = random.sample(dementia_samples, min_count)
        print(f"Applied 1:1 Class Balancing: {min_count} Control and {min_count} Dementia samples ({min_count*2} total).")

    balanced_samples = control_samples + dementia_samples
    
    print(f"Shuffling all {len(balanced_samples)} samples together with seed={seed}...")
    random.seed(seed)
    random.shuffle(balanced_samples)
    
    split_index = int(len(balanced_samples) * train_ratio)
    train_samples = balanced_samples[:split_index]
    test_samples = balanced_samples[split_index:]

    train_ctl = sum(1 for s in train_samples if s["label"] == "Control")
    train_dem = sum(1 for s in train_samples if s["label"] == "Dementia")
    test_ctl = sum(1 for s in test_samples if s["label"] == "Control")
    test_dem = sum(1 for s in test_samples if s["label"] == "Dementia")

    print("\n--- Balanced Train/Test Split Summary ---")
    print(f"Training Set ({int(train_ratio*100)}%): {len(train_samples)} samples (Control: {train_ctl}, Dementia: {train_dem})")
    print(f"Testing  Set ({int((1-train_ratio)*100)}%): {len(test_samples)} samples (Control: {test_ctl}, Dementia: {test_dem})")

    if use_specifiers:
        print("Transcripts: WITH CHAT specifiers")
    else:
        print("Transcripts: WITHOUT CHAT specifiers (markers removed)")
        train_samples = remove_markers_from_samples(train_samples)
        test_samples = remove_markers_from_samples(test_samples)
    
    return train_samples, test_samples
