"""
patient_page.py - PAGE 2: one patient's record.

Shows:
    - The patient's information (name, age, gender, notes)
    - Two confidence wheels (Control / Dementia) from the latest analysis
    - "View Last Detailed Analysis" button
    - Pressing Analyze adds a NEW analysis; older ones stay saved in the database
    - A list of all their transcripts (image + scenario + text)
    - "+ Add Transcript" button  -> goes to the 3-stage Add Transcript page
    - "Analyze" button (bottom-right) -> sends ALL transcripts to the LLM on the backend
"""

import tkinter as tk
from tkinter import messagebox

import config
import database
import api_client
from ui_helpers import (make_button, make_card, make_label, ScrollableFrame, load_image,
                        run_in_background, ConfidenceWheel, disable_button)


class PatientPage(tk.Frame):

    def __init__(self, app, patient_id):
        super().__init__(app, bg=config.COLOR_BACKGROUND, padx=24, pady=20)
        self.app = app
        self.patient_id = patient_id
        self.patient = database.get_patient(patient_id)
        self.thumbnails = []   # keep images here so Python does not delete them

        self.build_top_bar()
        self.build_info_card()
        self.build_bottom_bar()        # packed BEFORE the list so it stays at the bottom
        self.build_transcript_list()

    # ------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------
    def build_top_bar(self):
        top_bar = tk.Frame(self, bg=config.COLOR_BACKGROUND)
        top_bar.pack(fill="x")
        make_button(top_bar, "← Back", self.app.show_home, config.COLOR_SECONDARY).pack(side="left")
        make_label(top_bar, self.patient["name"], font=config.FONT_TITLE,
                   bg=config.COLOR_BACKGROUND).pack(side="left", padx=14)
        make_button(top_bar, "+ Add Transcript",
                    lambda: self.app.show_add_transcript(self.patient_id),
                    config.COLOR_ACCENT).pack(side="right")

    def build_info_card(self):
        """
        The header card:  patient info on the left,
        the two confidence wheels + 'View Last Detailed Analysis' on the right.
        """
        card = make_card(self)
        card.configure(pady=8)
        card.pack(fill="x", pady=12)

        # ---------- Left: patient information ----------
        info_area = tk.Frame(card, bg=config.COLOR_CARD)
        info_area.pack(side="left", fill="both", expand=True, anchor="n")

        make_label(info_area, "Patient Information", font=config.FONT_HEADING).pack(anchor="w", pady=(0, 4))
        lines = [
            f"Patient ID:  {self.patient_id}        Created:  {self.patient['created_at']}",
            f"Age:  {self.patient['age'] or '-'}        Gender:  {self.patient['gender'] or '-'}",
        ]
        for line in lines:
            make_label(info_area, line, color=config.COLOR_MUTED).pack(anchor="w")
        if self.patient["notes"]:
            make_label(info_area, "Notes:  " + self.patient["notes"], color=config.COLOR_MUTED,
                       wraplength=420, justify="left").pack(anchor="w", pady=(4, 0))

        # ---------- Right: analysis status + button ----------
        last_analysis = database.get_last_analysis(self.patient)

        status_area = tk.Frame(card, bg=config.COLOR_CARD)
        status_area.pack(side="right", fill="y", padx=(20, 0))

        make_label(status_area, "Latest Analysis", font=config.FONT_HEADING).pack(anchor="w")
        if last_analysis is None:
            if self.patient["transcripts"]:
                message = "No valid analysis available.\nPress Analyze to create one."
            else:
                message = "No valid analysis available.\nPlease add transcripts to analyze."
            make_label(status_area, message, color=config.COLOR_MUTED, justify="left").pack(anchor="w", pady=(4, 10))
        else:
            make_label(status_area, f"Result:  {last_analysis['overall_prediction']}",
                       font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(4, 0))
            make_label(status_area, f"{last_analysis['created_at']}   •   "
                                    f"{len(self.patient['analyses']) - 1} previous saved",
                       color=config.COLOR_MUTED).pack(anchor="w", pady=(0, 8))

        view_button = make_button(status_area, "View Last Detailed Analysis",
                                  lambda: self.app.show_results(self.patient_id))
        view_button.pack(anchor="w")
        if last_analysis is None:
            disable_button(view_button)

        # ---------- Right: the two confidence wheels ----------
        wheels_area = tk.Frame(card, bg=config.COLOR_CARD)
        wheels_area.pack(side="right", padx=10)

        control_wheel = ConfidenceWheel(wheels_area, "Control", config.COLOR_SUCCESS, size=96)
        dementia_wheel = ConfidenceWheel(wheels_area, "Dementia", config.COLOR_DANGER, size=96)
        control_wheel.pack(side="left", padx=8)
        dementia_wheel.pack(side="left", padx=8)

        if last_analysis is not None:
            control_percent, dementia_percent = database.get_confidence(last_analysis)
            control_wheel.set_value(control_percent)
            dementia_wheel.set_value(dementia_percent)
        # (if there is no analysis the wheels stay grey at 0%)

    def build_transcript_list(self):
        transcripts = self.patient["transcripts"]
        make_label(self, f"Transcripts ({len(transcripts)})", font=config.FONT_HEADING,
                   bg=config.COLOR_BACKGROUND).pack(anchor="w")

        if not transcripts:
            make_label(self, "No transcripts yet. Press '+ Add Transcript' to create the first one.",
                       color=config.COLOR_MUTED, bg=config.COLOR_BACKGROUND).pack(anchor="w", pady=20)
            return

        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True, pady=(6, 0))

        for number, transcript in enumerate(transcripts, start=1):
            self.build_transcript_card(scroll.inner, number, transcript)

    def build_transcript_card(self, parent, number, transcript):
        """One row in the list: thumbnail on the left, text on the right."""
        card = make_card(parent)
        card.pack(fill="x", pady=5, padx=(0, 6))

        # Thumbnail image
        image_path = database.full_path(transcript["image_path"])
        try:
            photo = load_image(image_path, 140, 105)
            self.thumbnails.append(photo)
            tk.Label(card, image=photo, bg=config.COLOR_CARD).pack(side="left", padx=(0, 14))
        except Exception:
            make_label(card, "[no image]", color=config.COLOR_MUTED, width=16).pack(side="left")

        # Text part
        text_area = tk.Frame(card, bg=config.COLOR_CARD)
        text_area.pack(side="left", fill="both", expand=True)

        make_label(text_area, f"Transcript #{number}   •   {transcript['created_at']}   •   "
                              f"{transcript['word_count']} words", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        make_label(text_area, "Scenario: " + shorten(transcript["scenario"], 140),
                   color=config.COLOR_MUTED, wraplength=650, justify="left").pack(anchor="w", pady=(2, 4))
        make_label(text_area, shorten(transcript["text"], 220), font=config.FONT_MONO,
                   wraplength=650, justify="left").pack(anchor="w")

        # Buttons on the right
        buttons = tk.Frame(card, bg=config.COLOR_CARD)
        buttons.pack(side="right")
        make_button(buttons, "View", lambda: TranscriptViewer(self, transcript)).pack(fill="x", pady=2)
        make_button(buttons, "Delete", lambda: self.delete_transcript(transcript),
                    config.COLOR_DANGER).pack(fill="x", pady=2)

    def build_bottom_bar(self):
        bottom_bar = tk.Frame(self, bg=config.COLOR_BACKGROUND)
        bottom_bar.pack(side="bottom", fill="x", pady=(12, 0))

        self.status_label = make_label(bottom_bar, "", color=config.COLOR_MUTED, bg=config.COLOR_BACKGROUND)
        self.status_label.pack(side="left", padx=12)

        # The ANALYZE button - bottom right
        self.analyze_button = make_button(bottom_bar, "Analyze  ▶", self.analyze)
        self.analyze_button.configure(font=("Segoe UI", 12, "bold"), padx=26, pady=10)
        self.analyze_button.pack(side="right")

    # ------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------
    def delete_transcript(self, transcript):
        if messagebox.askyesno("Delete transcript", "Delete this transcript? This cannot be undone."):
            database.delete_transcript(self.patient_id, transcript["id"])
            self.app.show_patient(self.patient_id)   # reload this page

    def analyze(self):
        if not self.patient["transcripts"]:
            messagebox.showinfo("No transcripts", "Add at least one transcript before analyzing.")
            return

        # Disable the button so it is not pressed twice
        self.analyze_button.configure(state="disabled", text="Analyzing...")
        self.status_label.configure(text="Sending transcripts to the LLM on the backend. This can take a minute...")

        run_in_background(
            self,
            work=lambda: api_client.analyze_patient(self.patient),
            on_success=self.analysis_finished,
            on_error=self.analysis_failed,
        )

    def analysis_finished(self, result):
        database.save_analysis(self.patient_id, result)
        self.app.show_results(self.patient_id)

    def analysis_failed(self, error):
        self.analyze_button.configure(state="normal", text="Analyze  ▶")
        self.status_label.configure(text="")
        messagebox.showerror("Analysis failed", f"Could not get a result from the LLM.\n\n{error}")


# ============================================================
# Pop-up window: show one full transcript
# ============================================================
class TranscriptViewer(tk.Toplevel):

    def __init__(self, parent, transcript):
        super().__init__(parent)
        self.title("Transcript - " + transcript["created_at"])
        self.configure(bg=config.COLOR_CARD, padx=16, pady=16)
        self.geometry("900x560")

        # Image on the left
        try:
            self.photo = load_image(database.full_path(transcript["image_path"]), 400, 400)
            tk.Label(self, image=self.photo, bg=config.COLOR_CARD).pack(side="left", anchor="n", padx=(0, 16))
        except Exception:
            pass

        right = tk.Frame(self, bg=config.COLOR_CARD)
        right.pack(side="left", fill="both", expand=True)

        make_label(right, "Scenario", font=config.FONT_HEADING).pack(anchor="w")
        make_label(right, transcript["scenario"], wraplength=420, justify="left",
                   color=config.COLOR_MUTED).pack(anchor="w", pady=(0, 10))

        make_label(right, "Transcript", font=config.FONT_HEADING).pack(anchor="w")
        text_box = tk.Text(right, font=config.FONT_MONO, wrap="word", height=15)
        text_box.insert("1.0", transcript["text"])
        text_box.configure(state="disabled")   # read only
        text_box.pack(fill="both", expand=True)


def shorten(text, max_length):
    """Cut long text and add '...' at the end."""
    text = " ".join(text.split())
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."
