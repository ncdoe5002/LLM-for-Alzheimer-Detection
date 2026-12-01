"""
api_client.py - Talking to the LLM on the backend laptop over the network (HTTP).

    POST {backend_url}/analyze   with the patient's transcripts as JSON
    -> returns the analysis as JSON

(Speech-to-text runs on this computer instead - see speech_to_text.py)
"""

import requests

import config

# ngrok shows a warning page to browsers; this header tells it we are a program
HEADERS = {"ngrok-skip-browser-warning": "true"}


def analyze_patient(patient):
    """
    Send ALL of a patient's transcripts to the LLM on the backend.
    Returns the dictionary the backend sends back, for example:

        {
            "overall_prediction": "Dementia",
            "dementia_count": 2,
            "control_count": 1,
            "summary": "2 of 3 transcripts ...",
            "transcript_results": [
                {"id": "a1b2c3d4", "prediction": "Dementia", "reasoning": "..."},
                ...
            ]
        }
    """
    settings = config.load_settings()
    if not settings["backend_url"]:
        raise Exception("The Backend URL is empty.\nOpen Settings on the home page and paste it in.")

    url = settings["backend_url"].rstrip("/") + "/analyze"

    # Only send what the LLM needs (no image files, no audio)
    data_to_send = {
        "patient": {
            "name": patient["name"],
            "age": patient["age"],
            "gender": patient["gender"],
        },
        "transcripts": [
            {"id": t["id"], "scenario": t["scenario"], "text": t["text"]}
            for t in patient["transcripts"]
        ],
    }

    # The LLM can take a while for many transcripts, so wait up to 10 minutes
    response = requests.post(url, json=data_to_send, headers=HEADERS, timeout=600)

    if response.status_code != 200:
        raise Exception(f"LLM backend error {response.status_code}: {response.text}")
    return response.json()


def check_server(base_url):
    """Return True if a server answers at base_url (used by the Settings window)."""
    try:
        response = requests.get(base_url, headers=HEADERS, timeout=5)
        return response.status_code == 200
    except Exception:
        return False
