"""
results_page.py - PAGE 4: the LLM's analysis of a patient.

Shows the MOST RECENT analysis saved for the patient:
    - Overall result (Control / Dementia) in a big coloured box
    - A summary of the LLM's response
    - The result and reasoning for every transcript
"""

import tkinter as tk

import config
import database
from ui_helpers import make_button, make_card, make_label, ScrollableFrame, load_image, ConfidenceWheel

RESULT_COLORS = {
    "Dementia": (config.COLOR_DANGER_LIGHT, config.COLOR_DANGER),    # (background, text)
    "Control": (config.COLOR_SUCCESS_LIGHT, config.COLOR_SUCCESS),
}
UNKNOWN_COLORS = (config.COLOR_TRACK, config.COLOR_MUTED)


class ResultsPage(tk.Frame):

    def __init__(self, app, patient_id):
        super().__init__(app, bg=config.COLOR_BACKGROUND, padx=24, pady=20)
        self.app = app
        self.patient_id = patient_id
        self.patient = database.get_patient(patient_id)
        self.analysis = database.get_last_analysis(self.patient)   # the newest one
        self.thumbnails = []

        # Look up transcripts by id, so we can show their date and image
        self.transcripts_by_id = {t["id"]: t for t in self.patient["transcripts"]}

        # ---------- Top bar ----------
        top_bar = tk.Frame(self, bg=config.COLOR_BACKGROUND)
        top_bar.pack(fill="x")
        make_button(top_bar, "← Back to Patient", lambda: app.show_patient(patient_id),
                    config.COLOR_SECONDARY).pack(side="left")
        make_label(top_bar, "Analysis Results", font=config.FONT_TITLE,
                   bg=config.COLOR_BACKGROUND).pack(side="left", padx=14)
        make_label(top_bar, f"Patient: {self.patient['name']}   •   {self.analysis['created_at']}",
                   color=config.COLOR_MUTED, bg=config.COLOR_BACKGROUND).pack(side="right")

        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True, pady=(14, 0))
        page = scroll.inner

        self.build_overall_card(page)
        self.build_summary_card(page)

        make_label(page, "Result for each transcript", font=config.FONT_HEADING,
                   bg=config.COLOR_BACKGROUND).pack(anchor="w", pady=(16, 4))
        for number, result in enumerate(self.analysis["transcript_results"], start=1):
            self.build_transcript_result(page, number, result)

        make_label(page, "⚠ This is an AI screening aid for a student project, not a medical diagnosis.",
                   font=config.FONT_SMALL, color=config.COLOR_MUTED,
                   bg=config.COLOR_BACKGROUND).pack(anchor="w", pady=(16, 0))

    # ------------------------------------------------------------
    def build_overall_card(self, parent):
        prediction = self.analysis.get("overall_prediction", "Unknown")
        background, text_color = RESULT_COLORS.get(prediction, UNKNOWN_COLORS)

        card = tk.Frame(parent, bg=background, padx=20, pady=16)
        card.pack(fill="x", padx=(0, 6))

        # Right side: the two confidence wheels
        control_percent, dementia_percent = database.get_confidence(self.analysis)
        for title, percent, color in [("Dementia", dementia_percent, config.COLOR_DANGER),
                                      ("Control", control_percent, config.COLOR_SUCCESS)]:
            wheel = ConfidenceWheel(card, title, color, bg=background)
            wheel.set_value(percent)
            wheel.pack(side="right", padx=8)

        # Left side: the text
        make_label(card, "Overall screening result", color=text_color, bg=background).pack(anchor="w")
        make_label(card, prediction, font=("Segoe UI", 28, "bold"), color=text_color,
                   bg=background).pack(anchor="w")

        dementia = self.analysis.get("dementia_count", 0)
        control = self.analysis.get("control_count", 0)
        make_label(card, f"{dementia} transcript(s) classified as Dementia   •   "
                         f"{control} transcript(s) classified as Control",
                   color=text_color, bg=background).pack(anchor="w")

    def build_summary_card(self, parent):
        card = make_card(parent)
        card.pack(fill="x", pady=(12, 0), padx=(0, 6))
        make_label(card, "Summary", font=config.FONT_HEADING).pack(anchor="w")
        make_label(card, self.analysis.get("summary", "No summary returned."),
                   wraplength=950, justify="left").pack(anchor="w", pady=(4, 0))

    def build_transcript_result(self, parent, number, result):
        card = make_card(parent)
        card.pack(fill="x", pady=5, padx=(0, 6))

        transcript = self.transcripts_by_id.get(result["transcript_id"])

        # Thumbnail (if the transcript still exists)
        if transcript:
            try:
                photo = load_image(database.full_path(transcript["image_path"]), 120, 90)
                self.thumbnails.append(photo)
                tk.Label(card, image=photo, bg=config.COLOR_CARD).pack(side="left", anchor="n", padx=(0, 14))
            except Exception:
                pass

        text_area = tk.Frame(card, bg=config.COLOR_CARD)
        text_area.pack(side="left", fill="both", expand=True)

        # Header row: "Transcript #1  [Dementia]"
        header = tk.Frame(text_area, bg=config.COLOR_CARD)
        header.pack(fill="x")
        title = f"Transcript #{number}"
        if transcript:
            title += f"   •   {transcript['created_at']}"
        make_label(header, title, font=("Segoe UI", 10, "bold")).pack(side="left")

        prediction = result.get("prediction", "Unknown")
        background, text_color = RESULT_COLORS.get(prediction, UNKNOWN_COLORS)
        badge_text = prediction
        if result.get("dementia_confidence") is not None:
            sure = result["dementia_confidence"] if prediction == "Dementia" else result["control_confidence"]
            badge_text = f"{prediction}  {sure:.0f}%"
        tk.Label(header, text=badge_text, bg=background, fg=text_color,
                 font=("Segoe UI", 9, "bold"), padx=10, pady=2).pack(side="left", padx=10)

        make_label(text_area, result.get("reasoning", ""), wraplength=800,
                   justify="left").pack(anchor="w", pady=(6, 0))
