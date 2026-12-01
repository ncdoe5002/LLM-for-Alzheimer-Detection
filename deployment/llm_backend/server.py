"""
server.py - The whole backend in one program:

    1. Loads Llama 3.2 3B (4-bit) + our trained LoRA adapter onto the GPU
    2. Runs the SQLite patient database (database/patient_data/patients.db)
    3. Serves both over HTTP so the frontend laptop can use them

Run it (from this folder):

    python server.py                       # LAN mode:  http://<this-laptop-ip>:8000
    python server.py --ngrok YOUR_TOKEN    # also prints a public https URL

Then on the frontend laptop: Home -> Settings -> Backend URL -> paste the address.

Endpoints
---------
    GET    /                                   health check  {"status": "running", ...}
    POST   /analyze                            run the LLM on a patient's transcripts

    GET    /patients                           all patients (+ transcript_count)
    POST   /patients                           create a patient       -> {"id": 3}
    GET    /patients/{id}                      one patient with transcripts + analyses
    DELETE /patients/{id}                      delete a patient
    POST   /patients/{id}/transcripts          add a transcript (image/audio sent as base64)
    DELETE /patients/{id}/transcripts/{tid}    delete a transcript
    POST   /patients/{id}/analyses             save an analysis result
    GET    /files/{path}                       download a saved image / audio file
"""

import os
import sys
import base64
import shutil
import argparse
import tempfile
import threading

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

BACKEND_FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BACKEND_FOLDER, "database"))


def choose_data_folder():
    """
    --data-dir PATH keeps the database somewhere else, e.g. Google Drive on Colab
    (Colab deletes /content when the session ends, Google Drive is kept).
    The first time, the bundled patient_data (existing patients) is copied there.
    This must run BEFORE "import database", because database.py reads the folder on import.
    """
    if "--data-dir" not in sys.argv:
        return
    target = os.path.abspath(sys.argv[sys.argv.index("--data-dir") + 1])
    if not os.path.exists(os.path.join(target, "patients.db")):
        bundled = os.path.join(BACKEND_FOLDER, "database", "patient_data")
        shutil.copytree(bundled, target, dirs_exist_ok=True)
        print(f"First run: copied the bundled patient data into {target}")
    os.environ["PATIENT_DATA_DIR"] = target
    print(f"Database folder: {target}")


choose_data_folder()

import database                                                   # noqa: E402
from prompts import SYSTEM_PROMPT, WHY_QUESTION, build_user_message  # noqa: E402

# ============================================================
# Settings (can be changed with command-line options, see bottom)
# ============================================================
# If a folder "base_model" exists next to this file, the base model is loaded from it
# (works offline). Otherwise it is downloaded from Hugging Face the first time (~2.2 GB).
BASE_MODEL_ID = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
LOCAL_BASE_MODEL = os.path.join(BACKEND_FOLDER, "base_model")
ADAPTERS_FOLDER = os.path.join(BACKEND_FOLDER, "adapters")
DEFAULT_ADAPTER = "lora_model_with_specifiers"
PORT = 8000

model = None
tokenizer = None
CONTROL_TOKEN = None
DEMENTIA_TOKEN = None
model_error = None          # text of the error if the model could not be loaded
loaded_adapter = None


# ============================================================
# Load the model once, when the server starts
# ============================================================
def load_model(adapter_name):
    global model, tokenizer, CONTROL_TOKEN, DEMENTIA_TOKEN, model_error, loaded_adapter
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    adapter_path = os.path.join(ADAPTERS_FOLDER, adapter_name)
    base = LOCAL_BASE_MODEL if os.path.isdir(LOCAL_BASE_MODEL) else BASE_MODEL_ID
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("No NVIDIA GPU found (torch.cuda.is_available() is False). "
                               "The 4-bit model needs a CUDA GPU.")
        if not os.path.isdir(adapter_path):
            raise RuntimeError(f"Adapter folder not found: {adapter_path}")

        print(f"Loading base model: {base}")
        print(f"Loading adapter:    {adapter_path}")
        print("(1-2 minutes; the first run also downloads the base model)")
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            base,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": 0},
        )
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model.eval()

        # First token of each answer word -> used for the confidence percentage
        CONTROL_TOKEN = tokenizer.encode("Control", add_special_tokens=False)[0]
        DEMENTIA_TOKEN = tokenizer.encode("Dementia", add_special_tokens=False)[0]
        loaded_adapter = adapter_name
        print(f"Model loaded on {torch.cuda.get_device_name(0)}!")
    except Exception as error:
        model_error = str(error)
        print("\n!!! The model could NOT be loaded:", model_error)
        print("!!! The database still works, but /analyze will return an error.\n")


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


def get_dementia_probability(messages):
    """0..1: how sure the model is that the next word is "Dementia" rather than "Control"."""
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
# Request shapes (what the frontend sends)
# ============================================================
class Transcript(BaseModel):
    id: str
    scenario: str
    text: str


class AnalyzeRequest(BaseModel):
    patient: dict
    transcripts: list[Transcript]


class NewPatient(BaseModel):
    name: str
    age: str = ""
    gender: str = ""
    notes: str = ""


class UploadedFile(BaseModel):
    filename: str          # only used for the extension (.jpg, .wav, ...)
    data_base64: str


class NewTranscript(BaseModel):
    scenario: str
    text: str
    image: UploadedFile | None = None
    audio: UploadedFile | None = None


app = FastAPI(title="Alzheimer's LLM Backend")
gpu_lock = threading.Lock()   # the GPU handles one request at a time


@app.get("/")
def health_check():
    return {
        "status": "running",
        "model_loaded": model is not None,
        "adapter": loaded_adapter,
        "model_error": model_error,
    }


# ------------------------------------------------------------
# LLM
# ------------------------------------------------------------
@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model is not loaded: {model_error}")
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


# ------------------------------------------------------------
# Database
# ------------------------------------------------------------
@app.get("/patients")
def list_patients():
    return database.get_all_patients()


@app.post("/patients")
def create_patient(patient: NewPatient):
    new_id = database.create_patient(patient.name, patient.age, patient.gender, patient.notes)
    return {"id": new_id}


@app.get("/patients/{patient_id}")
def get_patient(patient_id: int):
    patient = database.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail="Patient not found")
    return patient


@app.delete("/patients/{patient_id}")
def delete_patient(patient_id: int):
    database.delete_patient(patient_id)
    return {"deleted": patient_id}


def save_upload_to_temp(upload, temp_folder, name):
    """Write a base64 upload to a temp file and return its path (database.py copies it)."""
    if upload is None:
        return None
    extension = os.path.splitext(upload.filename)[1].lower()
    path = os.path.join(temp_folder, name + extension)
    with open(path, "wb") as f:
        f.write(base64.b64decode(upload.data_base64))
    return path


@app.post("/patients/{patient_id}/transcripts")
def add_transcript(patient_id: int, transcript: NewTranscript):
    if database.get_patient(patient_id) is None:
        raise HTTPException(status_code=404, detail="Patient not found")
    with tempfile.TemporaryDirectory() as temp_folder:
        transcript_id = database.add_transcript(
            patient_id=patient_id,
            image_path=save_upload_to_temp(transcript.image, temp_folder, "image"),
            scenario=transcript.scenario,
            text=transcript.text,
            audio_path=save_upload_to_temp(transcript.audio, temp_folder, "audio"),
        )
    return {"id": transcript_id}


@app.delete("/patients/{patient_id}/transcripts/{transcript_id}")
def delete_transcript(patient_id: int, transcript_id: str):
    database.delete_transcript(patient_id, transcript_id)
    return {"deleted": transcript_id}


@app.post("/patients/{patient_id}/analyses")
def save_analysis(patient_id: int, result: dict):
    if database.get_patient(patient_id) is None:
        raise HTTPException(status_code=404, detail="Patient not found")
    return {"id": database.save_analysis(patient_id, result)}


@app.get("/files/{relative_path:path}")
def get_file(relative_path: str):
    """Send a saved image/audio file. Only files inside patient_data can be read."""
    data_folder = os.path.realpath(database.DATA_FOLDER)
    path = os.path.realpath(os.path.join(data_folder, relative_path))
    if not path.startswith(data_folder + os.sep) or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)


# ============================================================
# Start
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Alzheimer's LLM backend (model + database)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--host", default="0.0.0.0",
                        help="0.0.0.0 = reachable from other laptops on the network")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER,
                        help="folder name inside adapters/ (default: %(default)s)")
    parser.add_argument("--ngrok", metavar="TOKEN",
                        help="also open a public https URL with ngrok (needs: pip install pyngrok)")
    parser.add_argument("--data-dir", metavar="FOLDER",
                        help="keep the database in this folder (on Colab: a Google Drive folder)")
    parser.add_argument("--no-model", action="store_true",
                        help="skip loading the LLM (database only, for testing)")
    args = parser.parse_args()

    if not args.no_model:
        load_model(args.adapter)

    # Find the IP of the network card that is actually connected (no data is sent)
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            lan_ip = s.getsockname()[0]
    except Exception:
        lan_ip = "<this-laptop-ip>   (run ipconfig to find it)"

    print("\n==================================================")
    print(" BACKEND IS RUNNING. In the frontend Settings use:")
    if not os.path.exists("/content"):          # not on Colab -> the LAN address is useful
        print(f"   http://{lan_ip}:{args.port}      (same Wi-Fi / network)")
    if args.ngrok:
        from pyngrok import ngrok, conf
        # Use a fresh ngrok config file for every run, so an old/wrong token saved
        # by an earlier run can never get in the way ("Authtoken already set").
        ngrok_config = conf.get_default()
        ngrok_config.config_path = os.path.join(tempfile.gettempdir(), f"ngrok_{os.getpid()}.yml")
        ngrok_config.auth_token = args.ngrok.strip()
        try:
            print(f"   {ngrok.connect(args.port).public_url}   (over the internet)")
        except Exception as error:
            print("\n!!! ngrok could not start:", error)
            print("!!! Check the token: copy ONLY the Authtoken from")
            print("!!! https://dashboard.ngrok.com/get-started/your-authtoken  (not an API key)")
            sys.exit(1)
    print("==================================================\n", flush=True)

    uvicorn.run(app, host=args.host, port=args.port)
