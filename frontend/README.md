# Frontend - Patient Records GUI (tkinter)

The desktop frontend for our senior project. Speech-to-text runs on this computer;
only the heavy LLM runs on Google Colab:

```
 ┌─────────────────────────────────┐   transcripts    ┌──────────────────────────────┐
 │  tkinter GUI (this computer)    │ ───────────────► │ Llama 3.2 + LoRA on Colab    │
 │  - SQLite (backend/database)    │ ◄─────────────── │ backend/llm/colab_package    │
 │  - Whisper speech-to-text       │  analysis JSON   │ https://xxxx.ngrok-free.app  │
 └─────────────────────────────────┘                  └──────────────────────────────┘
```

## Files

| File | What it does |
|---|---|
| `app.py` | **Start here.** Creates the window and switches between pages |
| `home_page.py` | Page 1: patient list, create / delete / open, Settings |
| `patient_page.py` | Page 2: patient info, transcripts, **Analyze** button |
| `add_transcript_page.py` | Page 3: the 3 stages (image + scenario → speech → review & save) |
| `results_page.py` | Page 4: LLM analysis results |
| `speech_to_text.py` | Local Whisper + VAD + CHAT markers (from the cookie-theft-transcriber) |
| `api_client.py` | HTTP call to the LLM on Colab |
| `audio_tools.py` | Microphone recording and playback |
| `ui_helpers.py` | Reusable buttons, cards, scrolling, image loading, background work |
| `config.py` | Colours, fonts, server address, and where to find `backend/database` |

## 1. Run the GUI

```powershell
cd "C:\Users\NumairsCH160--RTX\Desktop\Visual Code Projects\Python\Alzhimers LLM"
.\venv\Scripts\Activate.ps1
pip install -r frontend\requirements.txt
python frontend\app.py
```

## 2. Speech-to-text

Nothing to start - it runs inside the GUI. The first transcription downloads the
Whisper `small.en` model (~500 MB) once; after that a 30-second recording takes a few seconds.

## 3. Run the LLM on Google Colab

Everything for Colab is in `backend/llm/colab_package` (`train.py`, `server.py`, `data/`).
Follow its README: zip it, upload it, `!python train.py`, then
`!python server.py YOUR_NGROK_TOKEN`, and paste the printed URL into
**Home → ⚙ Settings → Colab LLM URL → Save**.

## Data format sent to Colab

`POST /analyze`
```json
{
  "patient": {"name": "Jane Doe", "age": "74", "gender": "Female"},
  "transcripts": [{"id": "a1b2c3d4", "scenario": "A mother is...", "text": "the boy [/] the boy..."}]
}
```

Response
```json
{
  "overall_prediction": "Dementia",
  "dementia_count": 2,
  "control_count": 1,
  "summary": "Across the transcripts the patient...",
  "transcript_results": [{"id": "a1b2c3d4", "prediction": "Dementia", "reasoning": "..."}]
}
```

## Database

Saving and loading patients is done by `backend/database/database.py`
(see `backend/database/README.md`). `config.py` adds that folder to Python's
search path, so frontend files can simply write `import database`.
