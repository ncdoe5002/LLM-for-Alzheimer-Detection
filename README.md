# Alzheimer's Speech Screening - Senior Project

A desktop app that records a patient describing a picture, turns the speech into a
CHAT-annotated transcript, and uses a fine-tuned LLM to screen the speech for signs of dementia.

```
Alzhimers LLM/
├── frontend/            tkinter app (pages, speech-to-text, Colab client)
├── backend/
│   ├── database/        SQLite database code + patient data
│   └── llm/             training data, training/testing scripts, trained model,
│                        and colab_package/ (runs the model as a server on Colab)
└── venv/                Python environment (leave it here)
```

```
 frontend (this PC)                                   backend/llm (Google Colab)
 ┌──────────────────────────────┐    transcripts      ┌──────────────────────────────┐
 │ tkinter GUI                  │ ──────────────────► │ server.py                    │
 │ Whisper speech-to-text       │ ◄────────────────── │ Llama 3.2 3B + LoRA          │
 └──────────────┬───────────────┘   analysis + %      └──────────────────────────────┘
                │ import database
 ┌──────────────▼───────────────┐
 │ backend/database (SQLite)    │
 └──────────────────────────────┘
```

## Run the app

```powershell
.\venv\Scripts\Activate.ps1
pip install -r frontend\requirements.txt
python frontend\app.py
```

## Run the LLM

See `backend/llm/colab_package/README.md`: zip the package, upload it to Colab,
`!python train.py`, then `!python server.py YOUR_NGROK_TOKEN`, and paste the URL into
the app's **⚙ Settings**.

## More detail

- `frontend/README.md` - the app's files and pages
- `backend/database/README.md` - the database tables
- `backend/llm/README.md` - training and evaluation scripts
