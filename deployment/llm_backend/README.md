# llm_backend — LLM server + patient database (runs on Google Colab)

```
llm_backend/
├── server.py            loads the model + adapter, serves the LLM and the database over HTTP
├── prompts.py           the prompt text the adapter was trained with
├── adapters/
│   └── lora_model_with_specifiers/   the trained LoRA adapter
├── database/
│   ├── database.py      SQLite code
│   └── patient_data/    patients.db + saved images and audio
└── requirements.txt
```

## Run on Colab

Runtime → Change runtime type → **T4 GPU**, then one cell per step:

**1. Upload and unzip** (pick `llm_backend.zip`)
```python
from google.colab import files
files.upload()
!unzip -o -q llm_backend.zip
%cd llm_backend
```

**2. Install libraries**
```python
!pip install -q -r requirements.txt
```

**3. Start the server** (free token: https://dashboard.ngrok.com/get-started/your-authtoken)
```python
!python server.py --ngrok YOUR_NGROK_TOKEN
```

It loads the model (first time downloads the base model, ~2.2 GB) and prints a
`https://….ngrok-free.dev` URL. On the frontend laptop:
**Home → ⚙ Settings → Backend URL → paste → Test → Save**.
The cell keeps running — that is the server. Stop it with ■.

## The database

Lives in `database/patient_data/` on Colab. Everything saved stays there while the
Colab session is running. When the session ends Colab deletes it, and the next session
starts again from the patients bundled in this zip.

## Options

| Command | What it does |
|---|---|
| `--ngrok TOKEN` | public https URL for the frontend laptop |
| `--port 9000` | another port (default 8000) |
| `--adapter NAME` | another adapter folder inside `adapters/` |
| `--data-dir FOLDER` | keep the database in another folder |
| `--no-model` | database only (testing without a GPU) |

## Endpoints

| Method | Path | |
|---|---|---|
| GET | `/` | health check (also says if the model loaded) |
| POST | `/analyze` | run the LLM on a patient's transcripts |
| GET / POST | `/patients` | list / create patients |
| GET / DELETE | `/patients/{id}` | one patient (with transcripts + analyses) / delete |
| POST | `/patients/{id}/transcripts` | add a transcript (image/audio as base64) |
| DELETE | `/patients/{id}/transcripts/{tid}` | delete a transcript |
| POST | `/patients/{id}/analyses` | save an analysis result |
| GET | `/files/{path}` | download a saved image/audio file |
