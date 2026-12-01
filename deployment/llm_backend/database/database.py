"""
database.py - Saving and loading patients with SQLite.

SQLite is a real SQL database that is built into Python (import sqlite3).
There is no server to install: the whole database is ONE file,
backend/database/patient_data/patients.db, which you can open with "DB Browser for SQLite".

THE TABLES (one patient has many transcripts and many analyses):

    patients                    transcripts                   analyses
    ---------                   -----------                   --------
    id  (PRIMARY KEY)  <---+--- patient_id (FOREIGN KEY)  +-- patient_id (FOREIGN KEY)
    name                   |    id (PRIMARY KEY)          |   id (PRIMARY KEY)  <---+
    age                    |    image_path                |   created_at            |
    gender                 |    scenario                  |   overall_prediction    |
    notes                  |    text                      |   control_confidence    |
    created_at             |    audio_path                |   dementia_confidence   |
                           |    created_at                |   control_count         |
                           |    word_count                |   dementia_count        |
                           +------------------------------+   summary               |
                                                                                    |
                                                transcript_results                  |
                                                ------------------                  |
                                                id (PRIMARY KEY)                    |
                                                analysis_id (FOREIGN KEY) ----------+
                                                transcript_id
                                                prediction
                                                control_confidence
                                                dementia_confidence
                                                reasoning

"ON DELETE CASCADE" means: delete a patient -> their transcripts and analyses
are deleted automatically too.

The rest of the app does not write SQL. It calls the functions below, which
return normal Python dictionaries, for example get_patient(1) returns:

    {"id": 1, "name": "Jane Doe", ..., "transcripts": [ {...}, ... ], "analyses": [ {...}, ... ]}
"""

import os
import uuid
import shutil
import sqlite3
from datetime import datetime

# ------------------------------------------------------------
# Where the data is stored (next to this file, in "patient_data")
# ------------------------------------------------------------
DATABASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
# server.py --data-dir sets PATIENT_DATA_DIR (e.g. a Google Drive folder on Colab)
DATA_FOLDER = os.environ.get("PATIENT_DATA_DIR") or os.path.join(DATABASE_FOLDER, "patient_data")
IMAGES_FOLDER = os.path.join(DATA_FOLDER, "images")    # copies of uploaded images
AUDIO_FOLDER = os.path.join(DATA_FOLDER, "audio")      # copies of recordings
DATABASE_FILE = os.path.join(DATA_FOLDER, "patients.db")

os.makedirs(IMAGES_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS patients (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    age         TEXT,
    gender      TEXT,
    notes       TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transcripts (
    id          TEXT PRIMARY KEY,
    patient_id  INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    image_path  TEXT,
    scenario    TEXT NOT NULL,
    text        TEXT NOT NULL,
    audio_path  TEXT,
    created_at  TEXT NOT NULL,
    word_count  INTEGER
);

CREATE TABLE IF NOT EXISTS analyses (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id           INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    created_at           TEXT NOT NULL,
    overall_prediction   TEXT,
    control_confidence   REAL,
    dementia_confidence  REAL,
    control_count        INTEGER,
    dementia_count       INTEGER,
    summary              TEXT
);

CREATE TABLE IF NOT EXISTS transcript_results (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id          INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    transcript_id        TEXT,
    prediction           TEXT,
    control_confidence   REAL,
    dementia_confidence  REAL,
    reasoning            TEXT
);
"""


def connect():
    """
    Open the database. We open a new connection for every function, which is
    simple and safe. Use it with 'with' so changes are saved (committed):

        with connect() as db:
            db.execute("INSERT ...")
    """
    connection = sqlite3.connect(DATABASE_FILE)
    connection.row_factory = sqlite3.Row               # rows behave like dictionaries
    connection.execute("PRAGMA foreign_keys = ON")     # needed for ON DELETE CASCADE
    return connection


def create_tables():
    """Create the tables the first time the app runs (does nothing if they exist)."""
    with connect() as db:
        db.executescript(CREATE_TABLES_SQL)


def now_text():
    """Current date and time as text, e.g. '2026-11-20 14:30'."""
    return datetime.now().strftime("%Y-%m-%d %H:%M")


# ============================================================
# PATIENTS
# ============================================================

def get_all_patients():
    """Every patient, plus how many transcripts each one has."""
    with connect() as db:
        rows = db.execute("""
            SELECT patients.*, COUNT(transcripts.id) AS transcript_count
            FROM patients
            LEFT JOIN transcripts ON transcripts.patient_id = patients.id
            GROUP BY patients.id
            ORDER BY patients.id
        """).fetchall()
    return [dict(row) for row in rows]


def get_patient(patient_id):
    """ONE patient with their transcripts and analyses, or None if not found."""
    with connect() as db:
        row = db.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if row is None:
            return None
        patient = dict(row)

        transcripts = db.execute(
            "SELECT * FROM transcripts WHERE patient_id = ? ORDER BY created_at, rowid",
            (patient_id,)).fetchall()
        patient["transcripts"] = [dict(t) for t in transcripts]

        analyses = db.execute(
            "SELECT * FROM analyses WHERE patient_id = ? ORDER BY id",   # oldest first, newest last
            (patient_id,)).fetchall()
        patient["analyses"] = []
        for analysis_row in analyses:
            analysis = dict(analysis_row)
            results = db.execute(
                "SELECT * FROM transcript_results WHERE analysis_id = ? ORDER BY id",
                (analysis["id"],)).fetchall()
            analysis["transcript_results"] = [dict(r) for r in results]
            patient["analyses"].append(analysis)
    return patient


def create_patient(name, age, gender, notes, created_at=None):
    """Add a new patient and return their new ID."""
    with connect() as db:
        cursor = db.execute(
            "INSERT INTO patients (name, age, gender, notes, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, age, gender, notes, created_at or now_text()))
        return cursor.lastrowid


def delete_patient(patient_id):
    """Delete a patient. Their transcripts and analyses are removed by ON DELETE CASCADE."""
    patient = get_patient(patient_id)
    if patient is None:
        return
    # The database only stores the file PATHS, so we delete the files ourselves
    for transcript in patient["transcripts"]:
        delete_saved_file(transcript["image_path"])
        delete_saved_file(transcript["audio_path"])
    with connect() as db:
        db.execute("DELETE FROM patients WHERE id = ?", (patient_id,))


# ============================================================
# TRANSCRIPTS
# ============================================================

def add_transcript(patient_id, image_path, scenario, text, audio_path=None):
    """
    Add a new transcript to a patient.
    The image and audio files are COPIED into the patient_data folder,
    so the record still works if the original file is moved or deleted.
    """
    transcript_id = uuid.uuid4().hex[:8]   # a short random id like "a1b2c3d4"
    with connect() as db:
        db.execute("""
            INSERT INTO transcripts
                (id, patient_id, image_path, scenario, text, audio_path, created_at, word_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            transcript_id,
            patient_id,
            copy_into_data_folder(image_path, IMAGES_FOLDER, transcript_id),
            scenario,
            text,
            copy_into_data_folder(audio_path, AUDIO_FOLDER, transcript_id),
            now_text(),
            len(text.split()),
        ))
    return transcript_id


def delete_transcript(patient_id, transcript_id):
    """Remove one transcript (and its image/audio files)."""
    with connect() as db:
        row = db.execute("SELECT * FROM transcripts WHERE id = ? AND patient_id = ?",
                         (transcript_id, patient_id)).fetchone()
        if row is None:
            return
        db.execute("DELETE FROM transcripts WHERE id = ?", (transcript_id,))
    delete_saved_file(row["image_path"])
    delete_saved_file(row["audio_path"])


# ============================================================
# ANALYSIS RESULTS (what the LLM sent back)
# ============================================================

def save_analysis(patient_id, result, created_at=None):
    """
    Store one LLM result. Each press of Analyze adds a NEW row,
    so older analyses are kept as history.
    """
    with connect() as db:
        cursor = db.execute("""
            INSERT INTO analyses
                (patient_id, created_at, overall_prediction, control_confidence,
                 dementia_confidence, control_count, dementia_count, summary)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            patient_id,
            created_at or now_text(),
            result.get("overall_prediction"),
            result.get("control_confidence"),     # may be None for old results
            result.get("dementia_confidence"),
            result.get("control_count", 0),
            result.get("dementia_count", 0),
            result.get("summary", ""),
        ))
        analysis_id = cursor.lastrowid

        for item in result.get("transcript_results", []):
            db.execute("""
                INSERT INTO transcript_results
                    (analysis_id, transcript_id, prediction, control_confidence,
                     dementia_confidence, reasoning)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                analysis_id,
                item.get("id"),
                item.get("prediction"),
                item.get("control_confidence"),
                item.get("dementia_confidence"),
                item.get("reasoning", ""),
            ))
    return analysis_id


def get_last_analysis(patient):
    """The newest analysis of a patient, or None if they were never analysed."""
    if patient["analyses"]:
        return patient["analyses"][-1]
    return None


def get_confidence(analysis):
    """
    Returns (control_percent, dementia_percent) for an analysis.
    Older analyses (made before the server sent confidence) only have counts,
    so for those we use the share of transcripts in each class instead.
    """
    if analysis.get("dementia_confidence") is not None:
        return analysis["control_confidence"], analysis["dementia_confidence"]

    total = (analysis.get("dementia_count") or 0) + (analysis.get("control_count") or 0)
    if total == 0:
        return 0, 0
    dementia = 100 * analysis["dementia_count"] / total
    return 100 - dementia, dementia


# ============================================================
# FILE HELPERS (images and audio are files; the database stores their paths)
# ============================================================

def copy_into_data_folder(source_path, target_folder, new_name):
    """
    Copy a file into target_folder and give it a new name.
    Returns the path RELATIVE to patient_data (e.g. 'images/a1b2c3d4.jpg'),
    or None if there was no file.
    """
    if not source_path:
        return None
    extension = os.path.splitext(source_path)[1].lower()
    destination = os.path.join(target_folder, new_name + extension)
    if os.path.abspath(source_path) != os.path.abspath(destination):
        shutil.copy(source_path, destination)
    return os.path.relpath(destination, DATA_FOLDER).replace("\\", "/")


def full_path(relative_path):
    """Turn 'images/a1b2c3d4.jpg' back into a full path on this computer."""
    if not relative_path:
        return None
    return os.path.join(DATA_FOLDER, relative_path)


def delete_saved_file(relative_path):
    """Delete a file in patient_data if it exists."""
    path = full_path(relative_path)
    if path and os.path.exists(path):
        os.remove(path)


# Make sure the tables exist as soon as this file is imported
create_tables()
