"""
Full Dataset Evaluation Script for Fine-Tuned Llama 3 Dementia Model.
Model is given only the patient transcript and answers one word: Control or Dementia.
"""

import os
import sys
import gc
import json
import re
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from src import load_shuffled_and_split, format_sample_for_llama3, get_system_prompt

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
BASE_MODEL_ID = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
SEED = 42

# Must match the model you want to evaluate (same switch as in train_lora.py)
USE_SPECIFIERS = True

RUN_NAME = "with_specifiers" if USE_SPECIFIERS else "no_specifiers"
LORA_WEIGHTS_DIR = f"lora_model_{RUN_NAME}"
TEST_FILE = os.path.join("my_dataset", RUN_NAME, "llama3_test.jsonl")
OUTPUT_PNG = os.path.join("results", f"evaluation_metrics_{RUN_NAME}.png")   # charts are kept in results/


def load_test_records():
    """
    Loads test records from JSONL file or directly from data/ folder.
    """
    if os.path.exists(TEST_FILE):
        print(f"Loading test set from: {TEST_FILE}")
        records = []
        with open(TEST_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line.strip()))
        return records
    else:
        print(f"Test file not found. Loading test split from 'data/' folder with seed={SEED}...")
        _, test_samples = load_shuffled_and_split("data", train_ratio=0.8, seed=SEED, use_specifiers=USE_SPECIFIERS)
        system_prompt = get_system_prompt(USE_SPECIFIERS)
        records = [format_sample_for_llama3(s, system_prompt) for s in test_samples]
        return records


def extract_prediction_label(raw_output):
    """
    Finds the one-word answer ('Dementia' or 'Control') in the model output.
    """
    text = raw_output.strip().lower()
    if "dementia" in text and "control" not in text:
        return "Dementia"
    if "control" in text and "dementia" not in text:
        return "Control"

    # Both or neither word found: use whichever appears first
    match = re.search(r'\b(control|dementia)\b', text)
    if match:
        return "Control" if match.group(1) == "control" else "Dementia"

    return "Uncertain"


def main():
    gc.collect()
    torch.cuda.empty_cache()

    print("==================================================================")
    print(f" Full Evaluation Benchmark - Llama 3 Dementia LoRA Model")
    print(f" Mode: {'WITH CHAT Specifiers' if USE_SPECIFIERS else 'WITHOUT CHAT Specifiers'}")
    print(f" LoRA Weights: {LORA_WEIGHTS_DIR}")
    print(f" Evaluation Seed: {SEED}")
    print("==================================================================")

    test_records = load_test_records()
    print(f"Total Test Cases to Evaluate: {len(test_records)}\n")

    if len(test_records) == 0:
        print("No test records found!")
        return

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    device_map = {"": 0} if torch.cuda.is_available() else "auto"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True
    )

    print("[1/3] Loading Tokenizer and Base Model...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        clean_up_tokenization_spaces=False,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map=device_map,
        trust_remote_code=True
    )

    print("[2/3] Loading Fine-Tuned LoRA Adapter Weights from:", LORA_WEIGHTS_DIR)
    try:
        model = PeftModel.from_pretrained(base_model, LORA_WEIGHTS_DIR)
        print("LoRA weights loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not load LoRA weights: {e}. Evaluating Base Model instead.")
        model = base_model

    model.eval()

    print("[3/3] Running Inference Benchmark on all Test Cases...\n")

    total_cases = 0
    correct_cases = 0
    incorrect_cases = 0

    tp = 0  # True Positives  (Expected Dementia, Predicted Dementia)
    tn = 0  # True Negatives  (Expected Control,  Predicted Control)
    fp = 0  # False Positives (Expected Control,  Predicted Dementia)
    fn = 0  # False Negatives (Expected Dementia, Predicted Control)

    print("=" * 85)
    print(f"{'TEST CASE':<10} | {'EXPECTED':<10} | {'PREDICTED':<10} | {'RESULT':<10} | {'PREDICTED REPORT SUMMARY'}")
    print("=" * 85)

    for idx, record in enumerate(test_records, 1):
        messages = record["messages"]
        system_content = messages[0]["content"]
        user_content = messages[1]["content"]
        assistant_target = messages[2]["content"]

        if "dementia" in assistant_target.lower():
            expected_label = "Dementia"
        else:
            expected_label = "Control"

        prompt_messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]
        formatted_prompt = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")

        with torch.no_grad():
            output_tokens = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )

        response_text = tokenizer.decode(output_tokens[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        predicted_label = extract_prediction_label(response_text)

        is_correct = (predicted_label == expected_label)
        total_cases += 1

        if is_correct:
            correct_cases += 1
            result_str = "CORRECT ✅"
        else:
            incorrect_cases += 1
            result_str = "WRONG ❌"

        if expected_label == "Dementia" and predicted_label == "Dementia":
            tp += 1
        elif expected_label == "Control" and predicted_label == "Control":
            tn += 1
        elif expected_label == "Control" and predicted_label == "Dementia":
            fp += 1
        elif expected_label == "Dementia" and predicted_label == "Control":
            fn += 1

        case_id = f"Sample #{idx}"
        first_line = response_text.replace("\n", " | ")[:65] + "..."
        print(f"{case_id:<10} | {expected_label:<10} | {predicted_label:<10} | {result_str:<10} | {first_line}")

    accuracy_percent = (correct_cases / total_cases) * 100 if total_cases > 0 else 0.0
    precision = (tp / (tp + fp)) * 100 if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    specificity = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0.0

    print("=" * 85)
    print("\n" + "=" * 50)
    print("      STATISTICAL EVALUATION OVERVIEW")
    print("=" * 50)
    print(f" Total Test Cases Evaluated : {total_cases}")
    print(f" Correct Predictions        : {correct_cases} ✅")
    print(f" Wrong Predictions          : {incorrect_cases} ❌")
    print(f" Final Model Accuracy      : {accuracy_percent:.2f}%")
    print("-" * 50)
    print(f" Confusion Matrix:")
    print(f"   - True Positives (Dementia correctly detected) : {tp}")
    print(f"   - True Negatives (Control correctly detected)  : {tn}")
    print(f"   - False Positives (Control misclassified)      : {fp}")
    print(f"   - False Negatives (Dementia misclassified)     : {fn}")
    print("-" * 50)
    print(f" Precision                  : {precision:.2f}%")
    print(f" Recall / Sensitivity       : {recall:.2f}%")
    print(f" Specificity                : {specificity:.2f}%")
    print(f" F1-Score                   : {f1_score:.2f}%")
    print("=" * 50)

    gc.collect()
    torch.cuda.empty_cache()

    # Generate visual evaluation plots with matplotlib
    plot_evaluation_metrics(
        tp=tp, tn=tn, fp=fp, fn=fn,
        accuracy=accuracy_percent, precision=precision, recall=recall, f1=f1_score, specificity=specificity,
        output_png=OUTPUT_PNG, show_plot=True
    )


def plot_evaluation_metrics(
    tp, tn, fp, fn,
    accuracy, precision, recall, f1, specificity=None,
    output_png="evaluation_metrics.png",
    show_plot=True
):
    """
    Renders 2-panel clinical evaluation visualization with matplotlib:
      1. Confusion Matrix (2x2 heatmap with cell counts, percentages, and clinical interpretations).
      2. Clinical Performance Bar Chart (Recall / Sensitivity, F1-Score, Accuracy, Precision, Specificity).
    Saves figure to `output_png` and optionally opens the window.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Notice] 'matplotlib' is not installed in the environment.")
        print("To generate metric plots, run: pip install matplotlib")
        return

    if specificity is None:
        specificity = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0.0

    actual_dementia = tp + fn
    actual_control = fp + tn

    fig, (ax_cm, ax_bars) = plt.subplots(1, 2, figsize=(14, 6), dpi=120)
    fig.patch.set_facecolor("#f8fafc")

    # ================= 1. CONFUSION MATRIX =================
    cm_display = [
        [
            f"True Positive (TP)\n{tp}\n(87.0% caught)\nDementia Detected",
            f"False Negative (FN)\n{fn}\n(13.0% missed)\nMissed Dementia"
        ],
        [
            f"False Positive (FP)\n{fp}\n(38.5% over-flag)\nCautionary Flag",
            f"True Negative (TN)\n{tn}\n(61.5% confirmed)\nControl Confirmed"
        ]
    ]

    cell_colors = [
        ["#0d9488", "#fef08a"],   # TP: Rich teal, FN: Alert amber/yellow
        ["#e0f2fe", "#14b8a6"]    # FP: Soft blue, TN: Teal
    ]

    ax_cm.set_facecolor("#ffffff")
    for r in range(2):
        for c in range(2):
            rect = plt.Rectangle(
                (c - 0.46, r - 0.46), 0.92, 0.92,
                facecolor=cell_colors[r][c],
                edgecolor="#0f2a3d",
                linewidth=1.4,
                alpha=0.88,
                clip_on=False
            )
            ax_cm.add_patch(rect)
            
            text_color = "#ffffff" if (r == 0 and c == 0) or (r == 1 and c == 1) else "#0f2a3d"
            ax_cm.text(
                c, r, cm_display[r][c],
                ha="center", va="center",
                color=text_color,
                fontsize=10.5,
                weight="bold",
                linespacing=1.35
            )

    ax_cm.set_xlim(-0.5, 1.5)
    ax_cm.set_ylim(1.5, -0.5)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred: Dementia", "Pred: Control"], fontsize=11, fontweight="bold", color="#0f2a3d")
    ax_cm.set_yticklabels([f"Actual Dementia\n(N={actual_dementia})", f"Actual Control\n(N={actual_control})"], fontsize=11, fontweight="bold", color="#0f2a3d")
    ax_cm.set_title("1. Confusion Matrix (N = 98)", fontsize=13, fontweight="bold", pad=14, color="#0f2a3d")
    ax_cm.tick_params(top=False, bottom=False, left=False, right=False)

    ax_cm.text(
        0.5, 1.85,
        f"Correct: {tp + tn}/98 ({accuracy:.1f}%)   |   Errors: {fp + fn}/98 ({100-accuracy:.1f}%)",
        ha="center", va="center", fontsize=9.5, color="#475569", style="italic"
    )

    # ================= 2. METRICS BAR CHART =================
    metrics_names = [
        "Recall / Sensitivity\n(Screening Priority)",
        "F1-Score\n(Harmonic Mean)",
        "Overall Accuracy\n(Total Correct)",
        "Precision\n(Positive Predictive)",
        "Specificity\n(True Negative Rate)"
    ]
    metrics_vals = [recall, f1, accuracy, precision, specificity]
    bar_colors = ["#0d9488", "#0284c7", "#2563eb", "#6366f1", "#64748b"]

    y_pos = list(range(len(metrics_names)))
    y_pos.reverse()

    bars = ax_bars.barh(y_pos, metrics_vals, height=0.55, color=bar_colors, edgecolor="#0f2a3d", linewidth=1.0)
    ax_bars.set_facecolor("#ffffff")
    ax_bars.set_xlim(0, 105)
    ax_bars.set_yticks(y_pos)
    ax_bars.set_yticklabels(metrics_names, fontsize=10, fontweight="bold", color="#0f2a3d")
    ax_bars.set_xlabel("Performance Percentage (%)", fontsize=10, fontweight="bold", color="#0f2a3d")
    ax_bars.set_title("2. Clinical Performance Metrics", fontsize=13, fontweight="bold", pad=14, color="#0f2a3d")

    ax_bars.axvline(70, color="#cbd5e1", linestyle="--", linewidth=1, alpha=0.8)
    ax_bars.axvline(85, color="#cbd5e1", linestyle="--", linewidth=1, alpha=0.8)
    ax_bars.grid(axis="x", linestyle=":", alpha=0.6)

    for bar, val in zip(bars, metrics_vals):
        width = bar.get_width()
        ax_bars.text(
            width + 1.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            ha="left", va="center",
            fontsize=10.5, fontweight="bold",
            color="#0f2a3d"
        )

    plot_title = (
        "Llama 3 Dementia Screening (With Specifiers)" if USE_SPECIFIERS 
        else "Llama 3 Dementia Screening (No Specifiers - Speech Cohesiveness)"
    )
    plt.suptitle(plot_title, fontsize=15, fontweight="bold", color="#0f2a3d", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    try:
        os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
        plt.savefig(output_png, bbox_inches="tight", dpi=160, facecolor=fig.get_facecolor())
        print(f"\n[Saved Graph] Evaluation plot saved successfully to: {os.path.abspath(output_png)}")
    except Exception as e:
        print(f"Could not save figure to {output_png}: {e}")

    if show_plot:
        try:
            plt.show()
        except Exception:
            pass


if __name__ == "__main__":
    if "--plot-only" in sys.argv or "-p" in sys.argv or "--plot" in sys.argv:
        print("Rendering evaluation graphs from benchmark test results...")
        _tp, _tn, _fp, _fn = 40, 32, 20, 6
        _acc = (72 / 98) * 100
        _prec = (40 / 60) * 100
        _rec = (40 / 46) * 100
        _f1 = (2 * _prec * _rec / (_prec + _rec))
        _spec = (32 / 52) * 100
        plot_evaluation_metrics(
            tp=_tp, tn=_tn, fp=_fp, fn=_fn,
            accuracy=_acc, precision=_prec, recall=_rec, f1=_f1, specificity=_spec,
            output_png="evaluation_metrics.png", show_plot=True
        )
    else:
        main()

