# Backend - Database (SQLite)

| File | What it does |
|---|---|
| `database.py` | All database code: creates the tables, saves and loads patients |
| `migrate_old_data.py` | One-time copy of the old TinyDB JSON data into SQLite (already run) |
| `patient_data/patients.db` | The SQLite database file |
| `patient_data/images/` | Copies of uploaded assessment images |
| `patient_data/audio/` | Copies of recordings |
| `patient_data/patients_db.json` | The old TinyDB file, kept only as a backup |

SQLite is built into Python (`import sqlite3`), so there is no server to install.
Open `patients.db` with **DB Browser for SQLite** (free) to show the tables in your presentation.

## Tables

| Table | One row per | Linked to |
|---|---|---|
| `patients` | patient | - |
| `transcripts` | transcript | `patients.id` |
| `analyses` | press of **Analyze** (history is kept) | `patients.id` |
| `transcript_results` | transcript inside one analysis | `analyses.id` |

- One patient can have any number of transcripts and analyses (one-to-many, linked by foreign keys).
- Deleting a patient deletes their transcripts and analyses automatically (`ON DELETE CASCADE`).
- Images and audio are stored as files; the database stores their paths.
- The full table definitions are at the top of `database.py`.
