"""
server.py - Run the trained model as a web server the tkinter GUI can talk to.

Run on Colab (after train.py):   !python server.py YOUR_NGROK_TOKEN

It prints a public URL like  https://xxxx.ngrok-free.app
Paste that into the GUI:  Home -> Settings -> Colab LLM URL

The server stays running until you stop the Colab cell (■ button).

Endpoints:
    GET  /          -> {"status": "running"}   (the GUI's "Test" button uses this)
    POST /analyze   -> analyses all transcripts of one patient
"""

import sys
import threading

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pyngrok import ngrok
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from prompts import SYSTEM_PROMPT, WHY_QUESTION, build_user_message

BASE_MODEL_ID = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
LORA_FOLDER = "lora_model"     # made by train.py
PORT = 8000


# ============================================================
# Load the model once, when the server starts
# ============================================================
print("Loading model... (1-2 minutes)")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ),
    device_map={"": 0},
)
model = PeftModel.from_pretrained(base_model, LORA_FOLDER)
model.eval()
print("Model loaded!")


# ============================================================
# Talking to the model
# ============================================================

def ask_model(messages, max_new_tokens):
    """Send a chat to the model and return its reply as text."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


# The first token of each answer word. We compare how likely the model is to start
# its answer with "Control" vs "Dementia" -> that gives us a confidence percentage.
CONTROL_TOKEN = tokenizer.encode("Control", add_special_tokens=False)[0]
DEMENTIA_TOKEN = tokenizer.encode("Dementia", add_special_tokens=False)[0]


def get_dementia_probability(messages):
    """
    Returns a number from 0 to 1: how sure the model is that the answer is "Dementia".

    Instead of letting the model WRITE a word, we look at its scores (logits) for the
    next word and keep only the two we care about. softmax turns those two scores
    into two probabilities that add up to 1 (e.g. Control 0.30, Dementia 0.70).
    """
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        next_word_scores = model(**inputs).logits[0, -1]
    two_scores = torch.stack([next_word_scores[CONTROL_TOKEN], next_word_scores[DEMENTIA_TOKEN]])
    control_prob, dementia_prob = torch.softmax(two_scores.float(), dim=0).tolist()
    return dementia_prob


def analyze_one_transcript(scenario, transcript):
    """1) get the label + confidence, 2) ask WHY."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(transcript, scenario)},
    ]
    dementia_prob = get_dementia_probability(messages)
    label = "Dementia" if dementia_prob >= 0.5 else "Control"

    messages.append({"role": "assistant", "content": label})
    messages.append({"role": "user", "content": WHY_QUESTION})
    reasoning = ask_model(messages, max_new_tokens=300)
    return label, dementia_prob, reasoning


def write_summary(results, overall):
    """Ask the normal Llama model (LoRA switched OFF) to summarise all the reasoning."""
    notes = "\n\n".join(f"Transcript {i}: {r['prediction']}. {r['reasoning']}"
                        for i, r in enumerate(results, start=1))
    messages = [
        {"role": "system", "content": "You summarise clinical speech-screening notes clearly for a clinician."},
        {"role": "user", "content": f"Overall result: {overall}.\n\n{notes}\n\n"
                                    "Write a short summary (4-6 sentences) of the main linguistic findings "
                                    "across all transcripts. Do not invent details."},
    ]
    with model.disable_adapter():
        return ask_model(messages, max_new_tokens=250)


# ============================================================
# The web server
# ============================================================

class Transcript(BaseModel):
    id: str
    scenario: str
    text: str


class AnalyzeRequest(BaseModel):
    patient: dict
    transcripts: list[Transcript]


app = FastAPI(title="Alzheimer's LLM Backend")
gpu_lock = threading.Lock()   # the GPU handles one request at a time


@app.get("/")
def health_check():
    return {"status": "running"}


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    if not request.transcripts:
        raise HTTPException(status_code=400, detail="No transcripts to analyze")
    print(f"\nAnalyzing {len(request.transcripts)} transcript(s) for {request.patient.get('name')}...")
    with gpu_lock:
        results = []
        for t in request.transcripts:
            label, dementia_prob, reasoning = analyze_one_transcript(t.scenario, t.text)
            results.append({
                "id": t.id,
                "prediction": label,
                "dementia_confidence": round(dementia_prob * 100, 1),
                "control_confidence": round((1 - dementia_prob) * 100, 1),
                "reasoning": reasoning,
            })
            print(f"  -> {label} ({dementia_prob:.0%} dementia)")

        dementia_count = sum(1 for r in results if r["prediction"] == "Dementia")
        control_count = sum(1 for r in results if r["prediction"] == "Control")

        # Patient-level confidence = the average over all their transcripts
        average_dementia = sum(r["dementia_confidence"] for r in results) / len(results)
        overall = "Dementia" if average_dementia >= 50 else "Control"

        summary = write_summary(results, overall)

    return {
        "overall_prediction": overall,
        "dementia_confidence": round(average_dementia, 1),
        "control_confidence": round(100 - average_dementia, 1),
        "dementia_count": dementia_count,
        "control_count": control_count,
        "summary": summary,
        "transcript_results": results,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:  python server.py YOUR_NGROK_TOKEN")
        print("Get a free token at https://dashboard.ngrok.com/get-started/your-authtoken")
        sys.exit(1)

    ngrok.set_auth_token(sys.argv[1])
    public_url = ngrok.connect(PORT).public_url
    print("\n==================================================")
    print(" PASTE THIS URL INTO THE GUI SETTINGS:")
    print(" ", public_url)
    print("==================================================\n", flush=True)

    uvicorn.run(app, host="0.0.0.0", port=PORT)
