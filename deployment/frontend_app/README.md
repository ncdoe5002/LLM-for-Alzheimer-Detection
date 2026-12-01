# frontend_app — Patient Records GUI (tkinter)

Runs on the **frontend laptop**. Speech-to-text (Whisper) runs here; the LLM **and the
patient database** run on the backend (`llm_backend`, on Google Colab).

```
 frontend laptop (this app)                     backend (Colab: llm_backend/server.py)
 ┌──────────────────────────────┐   HTTP        ┌───────────────────────────────────┐
 │ tkinter GUI                  │ ────────────► │ Llama 3.2 3B + LoRA adapter (GPU) │
 │ Whisper speech-to-text       │ ◄──────────── │ SQLite patients.db + images/audio │
 └──────────────────────────────┘               └───────────────────────────────────┘
```

## 1. Setup (once)

Python 3.10+ is needed.

**Windows:** double-click **`setup_frontend.bat`**, or:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Mac** (Terminal, inside the `frontend_app` folder):

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Mac, the first recording asks for **microphone permission** for Terminal (or VS Code):
allow it in System Settings → Privacy & Security → Microphone.

## 2. Start

1. The backend must be running first (Google Colab: `python server.py --ngrok TOKEN`).
   It prints an address like `https://xxxx.ngrok-free.dev`.
2. Start the app: Windows **`start_frontend.bat`**; Mac `source venv/bin/activate && python app.py`.
3. **Home → ⚙ Settings → Backend URL** → paste the address → **Test** → **Save**.
   The patient list loads as soon as you press Save.

The first transcription downloads the Whisper model (~500 MB) once.

## Files

| File | What it does |
|---|---|
| `app.py` | **Start here.** Creates the window and switches between pages |
| `home_page.py` | Page 1: patient list, create / delete / open, Settings |
| `patient_page.py` | Page 2: patient info, transcripts, **Analyze** button |
| `add_transcript_page.py` | Page 3: image + scenario → speech → review & save |
| `results_page.py` | Page 4: LLM analysis results |
| `database.py` | Same functions as the backend's database, but over HTTP |
| `api_client.py` | Sends transcripts to the backend LLM (`/analyze`) |
| `speech_to_text.py` | Local Whisper + VAD + CHAT markers |
| `audio_tools.py` | Microphone recording and playback |
| `ui_helpers.py`, `config.py` | Shared widgets, colours, settings |

`settings.json` (backend address) and `image_cache/` (downloaded images) are created
automatically.
