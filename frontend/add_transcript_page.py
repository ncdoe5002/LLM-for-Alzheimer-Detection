"""
add_transcript_page.py - PAGE 3: add a new transcript in THREE stages.

    Stage 1 - Image Upload and Scenario Description
    Stage 2 - Speech Transcription (record / load audio, listen, speech-to-text)
    Stage 3 - Review, edit and save

The page remembers what the user did in these variables:
    self.image_path, self.scenario, self.audio_path, self.transcript_text

Each stage is drawn by its own function (show_stage_1, show_stage_2, show_stage_3).
Moving between stages just clears the middle area and draws the next stage.
"""

import os
import time
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox

import config
import database
import audio_tools
import speech_to_text
from ui_helpers import make_button, make_card, make_label, load_image, run_in_background

# The standard "Cookie Theft" picture and its description (handy for demos)
COOKIE_THEFT_IMAGE = os.path.join(config.APP_FOLDER, "assets", "Cookietheft.jpeg")
COOKIE_THEFT_SCENARIO = (
    "A mother is standing at the kitchen sink washing dishes with water overflowing onto the floor. "
    "A boy standing on a tilting stool is reaching up to steal cookies from a cabinet jar while a "
    "girl stands nearby asking for one."
)

STAGE_NAMES = ["1. Image & Scenario", "2. Speech Transcription", "3. Review & Save"]


class AddTranscriptPage(tk.Frame):

    def __init__(self, app, patient_id):
        super().__init__(app, bg=config.COLOR_BACKGROUND, padx=24, pady=20)
        self.app = app
        self.patient_id = patient_id
        patient = database.get_patient(patient_id)

        # What the user has entered so far
        self.image_path = None
        self.scenario = ""
        self.audio_path = None
        self.transcript_text = ""

        # Microphone recorder
        self.recorder = audio_tools.Recorder()
        self.record_start_time = None

        # ---------- Top bar ----------
        top_bar = tk.Frame(self, bg=config.COLOR_BACKGROUND)
        top_bar.pack(fill="x")
        make_button(top_bar, "✕ Cancel", self.cancel, config.COLOR_SECONDARY).pack(side="left")
        make_label(top_bar, f"New Transcript for {patient['name']}", font=config.FONT_TITLE,
                   bg=config.COLOR_BACKGROUND).pack(side="left", padx=14)

        # ---------- Stage indicator (1 → 2 → 3) ----------
        steps_row = tk.Frame(self, bg=config.COLOR_BACKGROUND)
        steps_row.pack(fill="x", pady=14)
        self.step_labels = []
        for name in STAGE_NAMES:
            label = tk.Label(steps_row, text=name, font=("Segoe UI", 10, "bold"),
                             padx=14, pady=6)
            label.pack(side="left", padx=(0, 6))
            self.step_labels.append(label)

        # ---------- Middle area (changes for each stage) ----------
        self.content = tk.Frame(self, bg=config.COLOR_BACKGROUND)
        self.content.pack(fill="both", expand=True)

        self.show_stage_1()

    # ------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------
    def start_stage(self, stage_number):
        """Clear the middle area and highlight the current stage."""
        for widget in self.content.winfo_children():
            widget.destroy()
        for index, label in enumerate(self.step_labels):
            if index + 1 == stage_number:
                label.configure(bg=config.COLOR_PRIMARY, fg="white")
            elif index + 1 < stage_number:
                label.configure(bg=config.COLOR_SUCCESS_LIGHT, fg=config.COLOR_SUCCESS)   # finished stage
            else:
                label.configure(bg=config.COLOR_SECONDARY, fg=config.COLOR_MUTED)    # future stage

    def make_nav_bar(self):
        """The row of buttons at the bottom of each stage."""
        nav = tk.Frame(self.content, bg=config.COLOR_BACKGROUND)
        nav.pack(side="bottom", fill="x", pady=(12, 0))
        return nav

    def show_image(self, parent, max_width, max_height):
        """Show self.image_path inside parent."""
        if self.image_path:
            self.photo = load_image(self.image_path, max_width, max_height)   # self.photo keeps it alive
            tk.Label(parent, image=self.photo, bg=config.COLOR_CARD).pack()
        else:
            make_label(parent, "No image selected yet", color=config.COLOR_MUTED,
                       width=50, height=12).pack()

    def cancel(self):
        if self.recorder.is_recording:
            self.recorder.stop_and_save(os.path.join(tempfile.gettempdir(), "discarded.wav"))
        audio_tools.stop_audio()
        self.app.show_patient(self.patient_id)

    # ============================================================
    # STAGE 1 - Image Upload and Scenario Description
    # ============================================================
    def show_stage_1(self):
        self.start_stage(1)

        nav = self.make_nav_bar()
        make_button(nav, "Next: Speech  →", self.finish_stage_1).pack(side="right")

        # Left: image
        image_card = make_card(self.content)
        image_card.pack(side="left", fill="both", expand=True, padx=(0, 8))
        make_label(image_card, "Assessment Image", font=config.FONT_HEADING).pack(anchor="w")
        make_label(image_card, "Upload the picture the patient will describe.",
                   color=config.COLOR_MUTED).pack(anchor="w", pady=(0, 8))

        buttons = tk.Frame(image_card, bg=config.COLOR_CARD)
        buttons.pack(anchor="w", pady=(0, 10))
        make_button(buttons, "📁 Upload Image...", self.choose_image).pack(side="left")
        if os.path.exists(COOKIE_THEFT_IMAGE):
            make_button(buttons, "Use Cookie Theft picture", self.use_cookie_theft,
                        config.COLOR_SECONDARY).pack(side="left", padx=8)

        self.image_holder = tk.Frame(image_card, bg=config.COLOR_CARD)
        self.image_holder.pack(fill="both", expand=True)
        self.show_image(self.image_holder, 480, 360)

        # Right: scenario description
        scenario_card = make_card(self.content)
        scenario_card.pack(side="left", fill="both", expand=True, padx=(8, 0))
        make_label(scenario_card, "Scenario Description", font=config.FONT_HEADING).pack(anchor="w")
        make_label(scenario_card, "Briefly describe what is happening in the picture.\n"
                                  "The LLM compares the patient's speech with this description.",
                   color=config.COLOR_MUTED, justify="left").pack(anchor="w", pady=(0, 8))

        self.scenario_box = tk.Text(scenario_card, font=config.FONT_NORMAL, wrap="word", height=10)
        self.scenario_box.insert("1.0", self.scenario)
        self.scenario_box.pack(fill="both", expand=True)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose the assessment image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif"), ("All files", "*.*")],
        )
        if path:
            self.image_path = path
            self.refresh_stage_1_image()

    def use_cookie_theft(self):
        self.image_path = COOKIE_THEFT_IMAGE
        self.scenario_box.delete("1.0", "end")
        self.scenario_box.insert("1.0", COOKIE_THEFT_SCENARIO)
        self.refresh_stage_1_image()

    def refresh_stage_1_image(self):
        for widget in self.image_holder.winfo_children():
            widget.destroy()
        try:
            self.show_image(self.image_holder, 480, 360)
        except Exception as error:
            messagebox.showerror("Cannot open image", f"This file is not a valid image.\n\n{error}")
            self.image_path = None

    def finish_stage_1(self):
        self.scenario = self.scenario_box.get("1.0", "end").strip()
        if not self.image_path:
            messagebox.showwarning("Image missing", "Please upload an image first.")
            return
        if not self.scenario:
            messagebox.showwarning("Scenario missing", "Please write a short description of the scenario.")
            return
        self.show_stage_2()

    # ============================================================
    # STAGE 2 - Speech Transcription
    # ============================================================
    def show_stage_2(self):
        self.start_stage(2)

        nav = self.make_nav_bar()
        make_button(nav, "←  Back", self.show_stage_1, config.COLOR_SECONDARY).pack(side="left")
        self.transcribe_button = make_button(nav, "Transcribe Speech  →", self.transcribe, config.COLOR_ACCENT)
        self.transcribe_button.pack(side="right")
        make_button(nav, "Skip - type transcript manually", self.skip_to_manual,
                    config.COLOR_SECONDARY).pack(side="right", padx=8)

        # Left: the picture (so the patient can look at it while speaking)
        image_card = make_card(self.content)
        image_card.pack(side="left", fill="both", expand=True, padx=(0, 8))
        make_label(image_card, "Show this picture to the patient", font=config.FONT_HEADING).pack(anchor="w", pady=(0, 8))
        self.show_image(image_card, 560, 440)

        # Right: audio controls
        audio_card = make_card(self.content)
        audio_card.pack(side="left", fill="y", padx=(8, 0))
        make_label(audio_card, "Patient Speech", font=config.FONT_HEADING).pack(anchor="w")
        make_label(audio_card, "Record the patient describing the picture,\nor load an existing recording.",
                   color=config.COLOR_MUTED, justify="left").pack(anchor="w", pady=(0, 12))

        # Recording buttons
        self.record_button = make_button(audio_card, "● Start Recording", self.toggle_recording, config.COLOR_DANGER)
        self.record_button.pack(fill="x", pady=3)
        make_button(audio_card, "📁 Load Audio File...", self.load_audio_file,
                    config.COLOR_SECONDARY).pack(fill="x", pady=3)

        # Status + timer
        self.audio_status = make_label(audio_card, "", color=config.COLOR_MUTED, wraplength=260, justify="left")
        self.audio_status.pack(anchor="w", pady=(14, 4))
        self.timer_label = make_label(audio_card, "00:00", font=("Segoe UI", 22, "bold"))
        self.timer_label.pack(anchor="w")

        # Playback buttons
        make_label(audio_card, "Listen", font=config.FONT_HEADING).pack(anchor="w", pady=(18, 4))
        playback = tk.Frame(audio_card, bg=config.COLOR_CARD)
        playback.pack(fill="x")
        make_button(playback, "▶ Play", self.play_audio).pack(side="left", expand=True, fill="x", padx=(0, 3))
        make_button(playback, "■ Stop", audio_tools.stop_audio, config.COLOR_SECONDARY).pack(
            side="left", expand=True, fill="x", padx=(3, 0))

        self.update_audio_status()

    def update_audio_status(self):
        if self.audio_path:
            name = os.path.basename(self.audio_path)
            seconds = audio_tools.get_duration_seconds(self.audio_path)
            if seconds is not None:
                self.timer_label.configure(text=format_time(seconds))
            self.audio_status.configure(text=f"Audio ready: {name}\nPress 'Transcribe Speech' when done.")
        else:
            self.audio_status.configure(text="No audio yet.")

    # --- Recording ---
    def toggle_recording(self):
        if not self.recorder.is_recording:
            try:
                self.recorder.start()
            except Exception as error:
                messagebox.showerror("Microphone error", f"Could not start the microphone.\n\n{error}")
                return
            self.record_start_time = time.time()
            self.record_button.configure(text="■ Stop Recording")
            self.audio_status.configure(text="Recording... the patient can speak now.")
            self.tick_timer()
        else:
            save_path = os.path.join(tempfile.gettempdir(), "patient_recording.wav")
            if self.recorder.stop_and_save(save_path):
                self.audio_path = save_path
            self.record_button.configure(text="● Start Recording")
            self.update_audio_status()

    def tick_timer(self):
        """Update the timer once per second while recording."""
        if self.recorder.is_recording:
            self.timer_label.configure(text=format_time(time.time() - self.record_start_time))
            self.after(500, self.tick_timer)

    def load_audio_file(self):
        path = filedialog.askopenfilename(
            title="Choose a recording",
            filetypes=[("Audio", "*.wav *.webm *.mp4 *.m4a"), ("All files", "*.*")],
        )
        if path:
            self.audio_path = path
            self.update_audio_status()

    def play_audio(self):
        if not self.audio_path:
            messagebox.showinfo("No audio", "Record or load audio first.")
            return
        audio_tools.play_audio(self.audio_path)

    # --- Speech to text ---
    def transcribe(self):
        if self.recorder.is_recording:
            self.toggle_recording()   # stop recording first
        if not self.audio_path:
            messagebox.showinfo("No audio", "Record or load the patient's speech first.")
            return

        audio_tools.stop_audio()
        self.transcribe_button.configure(state="disabled", text="Transcribing...")
        self.audio_status.configure(text="Transcribing on this computer...\n"
                                         "The first time also downloads the\nWhisper model, so it takes longer.")

        run_in_background(
            self,
            work=lambda: speech_to_text.transcribe(self.audio_path),
            on_success=self.transcription_finished,
            on_error=self.transcription_failed,
        )

    def transcription_finished(self, text):
        self.transcript_text = text.strip()
        if not self.transcript_text:
            messagebox.showwarning("No speech found", "The transcriber did not hear any speech.\n"
                                                      "You can still type the transcript yourself.")
        self.show_stage_3()

    def transcription_failed(self, error):
        self.transcribe_button.configure(state="normal", text="Transcribe Speech  →")
        self.update_audio_status()
        messagebox.showerror(
            "Transcription failed",
            "Speech-to-text did not work for this audio.\n"
            "You can try again, or press 'Skip' and type the transcript.\n\n" + str(error),
        )

    def skip_to_manual(self):
        if self.recorder.is_recording:
            self.toggle_recording()
        self.show_stage_3()

    # ============================================================
    # STAGE 3 - Review and Save
    # ============================================================
    def show_stage_3(self):
        self.start_stage(3)

        nav = self.make_nav_bar()
        make_button(nav, "←  Back", self.back_to_stage_2, config.COLOR_SECONDARY).pack(side="left")
        make_button(nav, "✔ Save Transcript", self.save, config.COLOR_ACCENT).pack(side="right")

        # Left: small image + scenario (for reference)
        left_card = make_card(self.content)
        left_card.pack(side="left", fill="y", padx=(0, 8))
        self.show_image(left_card, 320, 240)
        make_label(left_card, "Scenario", font=config.FONT_HEADING).pack(anchor="w", pady=(10, 0))
        make_label(left_card, self.scenario, color=config.COLOR_MUTED, wraplength=320,
                   justify="left").pack(anchor="w")
        if self.audio_path:
            make_button(left_card, "▶ Play audio again", self.play_audio).pack(anchor="w", pady=(12, 0))

        # Right: editable transcript
        right_card = make_card(self.content)
        right_card.pack(side="left", fill="both", expand=True, padx=(8, 0))
        make_label(right_card, "Review Transcript", font=config.FONT_HEADING).pack(anchor="w")
        make_label(right_card,
                   "Check the text against the audio and fix any mistakes before saving.\n"
                   "CHAT markers:  (.) pause   [/] repetition   [//] self-correction   &uh filler",
                   color=config.COLOR_MUTED, justify="left").pack(anchor="w", pady=(0, 8))

        self.transcript_box = tk.Text(right_card, font=config.FONT_MONO, wrap="word", undo=True)
        self.transcript_box.insert("1.0", self.transcript_text)
        self.transcript_box.pack(fill="both", expand=True)
        self.transcript_box.bind("<KeyRelease>", lambda event: self.update_word_count())

        self.word_count_label = make_label(right_card, "", color=config.COLOR_MUTED)
        self.word_count_label.pack(anchor="e", pady=(4, 0))
        self.update_word_count()

    def update_word_count(self):
        words = len(self.transcript_box.get("1.0", "end").split())
        self.word_count_label.configure(text=f"{words} words")

    def back_to_stage_2(self):
        # Remember the edits so they are not lost
        self.transcript_text = self.transcript_box.get("1.0", "end").strip()
        self.show_stage_2()

    def save(self):
        text = self.transcript_box.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty transcript", "The transcript is empty.")
            return

        sure = messagebox.askyesno("Save transcript",
                                   "Save this transcript to the patient's record?")
        if not sure:
            return

        audio_tools.stop_audio()
        database.add_transcript(
            patient_id=self.patient_id,
            image_path=self.image_path,
            scenario=self.scenario,
            text=text,
            audio_path=self.audio_path,
        )
        messagebox.showinfo("Saved", "The transcript was added to the patient's record.")
        self.app.show_patient(self.patient_id)


def format_time(seconds):
    """75 -> '01:15'"""
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
