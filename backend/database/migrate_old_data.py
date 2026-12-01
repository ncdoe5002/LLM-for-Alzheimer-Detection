"""
migrate_old_data.py - ONE-TIME script: copy patients from the old TinyDB JSON file
(backend/database/patient_data/patients_db.json) into the SQLite database (patient_data/patients.db).

    python migrate_old_data.py

- Keeps the same patient IDs, transcript IDs, dates and image/audio files.
- Does NOT change or delete the old JSON file (keep it as a backup).
- Refuses to run if the SQLite database already has patients, so it can't copy twice.
"""

import os
import json

import database

OLD_FILE = os.path.join(database.DATA_FOLDER, "patients_db.json")


def main():
    if not os.path.exists(OLD_FILE):
        print("No old data found at", OLD_FILE)
        return
    if database.get_all_patients():
        print("The SQLite database already has patients - nothing was copied.")
        return

    with open(OLD_FILE, encoding="utf-8") as f:
        old_patients = json.load(f).get("patients", {})

    with database.connect() as db:
        for old_id, p in old_patients.items():
            db.execute(
                "INSERT INTO patients (id, name, age, gender, notes, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (int(old_id), p["name"], p["age"], p["gender"], p["notes"], p["created_at"]))

            for t in p["transcripts"]:
                db.execute("""
                    INSERT INTO transcripts
                        (id, patient_id, image_path, scenario, text, audio_path, created_at, word_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (t["id"], int(old_id), t["image_path"], t["scenario"], t["text"],
                      t["audio_path"], t["created_at"], t["word_count"]))

    # Analyses go through the normal save function (it also saves each transcript's result)
    for old_id, p in old_patients.items():
        for analysis in p["analyses"]:
            database.save_analysis(int(old_id), analysis, created_at=analysis["created_at"])

    for patient in database.get_all_patients():
        full = database.get_patient(patient["id"])
        print(f"Copied patient {patient['id']} ({patient['name']}): "
              f"{len(full['transcripts'])} transcripts, {len(full['analyses'])} analyses")
    print("\nDone! The old file was left untouched as a backup:", OLD_FILE)


if __name__ == "__main__":
    main()
