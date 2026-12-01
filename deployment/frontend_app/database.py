"""
database.py (frontend version) - The patient database now lives on the BACKEND laptop.

This file has the SAME function names as backend/database/database.py, but every
function sends an HTTP request to the backend server instead of opening SQLite.
So the pages (home_page.py, patient_page.py, ...) did not need to change:
they still write  database.get_patient(3).

Images and audio are uploaded to the backend when a transcript is saved, and
downloaded into a local cache folder (image_cache/) when a page wants to show them.
"""

import os
import base64

import requests

import config

HEADERS = {"ngrok-skip-browser-warning": "true"}
CACHE_FOLDER = os.path.join(config.APP_FOLDER, "image_cache")


def backend_url():
    url = config.load_settings()["backend_url"].strip().rstrip("/")
    if not url:
        raise Exception("The Backend URL is empty.\nOpen Settings on the home page and paste it in.")
    return url


def call(method, path, json=None, timeout=30):
    """Send one request to the backend and return the JSON answer."""
    try:
        response = requests.request(method, backend_url() + path, json=json,
                                    headers=HEADERS, timeout=timeout)
    except requests.exceptions.RequestException as error:
        raise Exception(f"Could not reach the backend at {backend_url()}\n"
                        f"Is server.py running on the backend laptop?\n\n{error}")
    if response.status_code != 200:
        raise Exception(f"Backend error {response.status_code}: {response.text}")
    return response.json()


# ============================================================
# PATIENTS
# ============================================================

def get_all_patients():
    return call("GET", "/patients")


def get_patient(patient_id):
    try:
        return call("GET", f"/patients/{patient_id}")
    except Exception as error:
        if "Backend error 404" in str(error):
            return None
        raise


def create_patient(name, age, gender, notes):
    return call("POST", "/patients", {"name": name, "age": age, "gender": gender, "notes": notes})["id"]


def delete_patient(patient_id):
    call("DELETE", f"/patients/{patient_id}")


# ============================================================
# TRANSCRIPTS
# ============================================================

def encode_file(path):
    """Read a local file as base64 text so it can travel inside JSON."""
    if not path:
        return None
    with open(path, "rb") as f:
        return {"filename": os.path.basename(path), "data_base64": base64.b64encode(f.read()).decode()}


def add_transcript(patient_id, image_path, scenario, text, audio_path=None):
    body = {
        "scenario": scenario,
        "text": text,
        "image": encode_file(image_path),
        "audio": encode_file(audio_path),
    }
    return call("POST", f"/patients/{patient_id}/transcripts", body, timeout=120)["id"]


def delete_transcript(patient_id, transcript_id):
    call("DELETE", f"/patients/{patient_id}/transcripts/{transcript_id}")


# ============================================================
# ANALYSIS RESULTS
# ============================================================

def save_analysis(patient_id, result):
    return call("POST", f"/patients/{patient_id}/analyses", result)["id"]


def get_last_analysis(patient):
    """The newest analysis of a patient, or None if they were never analysed."""
    if patient["analyses"]:
        return patient["analyses"][-1]
    return None


def get_confidence(analysis):
    """Returns (control_percent, dementia_percent) for an analysis."""
    if analysis.get("dementia_confidence") is not None:
        return analysis["control_confidence"], analysis["dementia_confidence"]

    total = (analysis.get("dementia_count") or 0) + (analysis.get("control_count") or 0)
    if total == 0:
        return 0, 0
    dementia = 100 * analysis["dementia_count"] / total
    return 100 - dementia, dementia


# ============================================================
# FILES
# ============================================================

def full_path(relative_path):
    """
    'images/a1b2c3d4.jpg' -> a local file path the pages can open.
    The file is downloaded from the backend the first time, then kept in image_cache/.
    """
    if not relative_path:
        return None
    local_path = os.path.join(CACHE_FOLDER, *relative_path.split("/"))
    if not os.path.exists(local_path):
        response = requests.get(f"{backend_url()}/files/{relative_path}", headers=HEADERS, timeout=30)
        if response.status_code != 200:
            return None
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(response.content)
    return local_path
