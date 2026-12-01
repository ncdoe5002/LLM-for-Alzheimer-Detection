"""
app.py - START THE PROGRAM FROM HERE.

    python app.py

How the app works:
    The App is ONE window. Each screen ("page") is a tk.Frame.
    To change screens we destroy the old page and create the new one.

    Home page  ->  Patient page  ->  Add Transcript page (3 stages)
                   Patient page  ->  Results page (after pressing Analyze)
"""

import tkinter as tk
from tkinter import ttk

import config
from home_page import HomePage
from patient_page import PatientPage
from add_transcript_page import AddTranscriptPage
from results_page import ResultsPage


class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Alzheimer's Speech Screening - Patient Records")
        self.geometry("1150x750")
        self.minsize(900, 600)
        self.configure(bg=config.COLOR_BACKGROUND)

        # Make the table (Treeview) look a bit nicer
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Treeview", rowheight=32, font=config.FONT_NORMAL,
                        background=config.COLOR_CARD, fieldbackground=config.COLOR_CARD,
                        foreground=config.COLOR_TEXT, borderwidth=0)
        style.map("Treeview",
                  background=[("selected", config.COLOR_PRIMARY)],   # selected row = blue
                  foreground=[("selected", "white")])
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"),
                        background=config.COLOR_SECONDARY, foreground=config.COLOR_PRIMARY,
                        relief="flat")
        style.map("Treeview.Heading", background=[("active", config.COLOR_BORDER)])
        style.configure("TCombobox", fieldbackground=config.COLOR_CARD, foreground=config.COLOR_TEXT)

        self.current_page = None
        self.show_home()

    # ------------------------------------------------------------
    # Page switching
    # ------------------------------------------------------------
    def show_page(self, page_class, **options):
        """Remove the current page and show a new one."""
        if self.current_page is not None:
            self.current_page.destroy()
        self.current_page = page_class(self, **options)
        self.current_page.pack(fill="both", expand=True)

    def show_home(self):
        self.show_page(HomePage)

    def show_patient(self, patient_id):
        self.show_page(PatientPage, patient_id=patient_id)

    def show_add_transcript(self, patient_id):
        self.show_page(AddTranscriptPage, patient_id=patient_id)

    def show_results(self, patient_id):
        self.show_page(ResultsPage, patient_id=patient_id)


if __name__ == "__main__":
    app = App()
    app.mainloop()
