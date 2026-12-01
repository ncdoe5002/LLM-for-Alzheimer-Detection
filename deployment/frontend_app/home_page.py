"""
home_page.py - PAGE 1: the list of all patient records.

What you can do here:
    - See every patient in a table
    - Search patients by name
    - Create a new patient       (+ New Patient)
    - Delete a patient           (Delete)
    - Open a patient's record    (Open, or double-click a row)
    - Change server addresses    (Settings)
"""

import tkinter as tk
from tkinter import ttk, messagebox

import config
import database
import api_client
from ui_helpers import make_button, make_card, make_label


class HomePage(tk.Frame):

    def __init__(self, app):
        super().__init__(app, bg=config.COLOR_BACKGROUND, padx=24, pady=20)
        self.app = app

        # ---------- Top bar: title + buttons ----------
        top_bar = tk.Frame(self, bg=config.COLOR_BACKGROUND)
        top_bar.pack(fill="x")

        make_label(top_bar, "Patient Records", font=config.FONT_TITLE,
                   bg=config.COLOR_BACKGROUND).pack(side="left")

        make_button(top_bar, "+ New Patient", self.open_new_patient_window,
                    config.COLOR_ACCENT).pack(side="right")
        make_button(top_bar, "⚙ Settings", self.open_settings_window,
                    config.COLOR_SECONDARY).pack(side="right", padx=8)

        make_label(self, "Select a patient and press Open (or double-click) to view their transcripts.",
                   color=config.COLOR_MUTED, bg=config.COLOR_BACKGROUND).pack(anchor="w", pady=(4, 14))

        # ---------- Search box ----------
        card = make_card(self)
        card.pack(fill="both", expand=True)

        search_row = tk.Frame(card, bg=config.COLOR_CARD)
        search_row.pack(fill="x", pady=(0, 10))
        make_label(search_row, "Search by name:").pack(side="left")
        self.search_text = tk.StringVar()
        # Every time the text changes, refresh the table
        self.search_text.trace_add("write", lambda *args: self.refresh_table())
        tk.Entry(search_row, textvariable=self.search_text, font=config.FONT_NORMAL,
                 width=30).pack(side="left", padx=8)

        # ---------- Patient table ----------
        columns = ("id", "name", "age", "gender", "transcripts", "created")
        self.table = ttk.Treeview(card, columns=columns, show="headings", selectmode="browse")

        headings = {"id": "ID", "name": "Name", "age": "Age", "gender": "Gender",
                    "transcripts": "Transcripts", "created": "Created"}
        widths = {"id": 60, "name": 260, "age": 70, "gender": 100, "transcripts": 110, "created": 160}
        for column in columns:
            self.table.heading(column, text=headings[column], anchor="w")
            self.table.column(column, width=widths[column], anchor="w")

        scrollbar = ttk.Scrollbar(card, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Double-click a row = open it
        self.table.bind("<Double-1>", lambda event: self.open_selected_patient())

        # ---------- Bottom buttons ----------
        bottom_bar = tk.Frame(self, bg=config.COLOR_BACKGROUND)
        bottom_bar.pack(fill="x", pady=(12, 0))
        make_button(bottom_bar, "Delete", self.delete_selected_patient,
                    config.COLOR_DANGER).pack(side="left")
        make_button(bottom_bar, "Open Patient Record →",
                    self.open_selected_patient).pack(side="right")

        # Shows "not connected" problems (e.g. the Backend URL is not set yet)
        self.connection_label = make_label(self, "", color=config.COLOR_DANGER,
                                           bg=config.COLOR_BACKGROUND, justify="left")
        self.connection_label.pack(anchor="w", pady=(8, 0))

        self.refresh_table()

    # ------------------------------------------------------------
    # Table
    # ------------------------------------------------------------
    def refresh_table(self):
        """Clear the table and fill it again from the database."""
        for row in self.table.get_children():
            self.table.delete(row)

        try:
            patients = database.get_all_patients()
        except Exception as error:
            self.connection_label.configure(
                text="Not connected to the backend. Press ⚙ Settings, paste the Backend URL, then Save."
                     + "\n" + str(error).splitlines()[0])
            return
        self.connection_label.configure(text="")

        search = self.search_text.get().lower()
        for patient in patients:
            if search and search not in patient["name"].lower():
                continue
            # iid = the row's id inside the table; we use the patient's id
            self.table.insert("", "end", iid=str(patient["id"]), values=(
                patient["id"],
                patient["name"],
                patient["age"],
                patient["gender"],
                patient["transcript_count"],
                patient["created_at"],
            ))

    def get_selected_id(self):
        """Return the selected patient's ID, or None if nothing is selected."""
        selected = self.table.selection()
        if not selected:
            messagebox.showinfo("No patient selected", "Please click on a patient first.")
            return None
        return int(selected[0])

    # ------------------------------------------------------------
    # Button actions
    # ------------------------------------------------------------
    def open_selected_patient(self):
        patient_id = self.get_selected_id()
        if patient_id is not None:
            self.app.show_patient(patient_id)

    def delete_selected_patient(self):
        patient_id = self.get_selected_id()
        if patient_id is None:
            return
        patient = database.get_patient(patient_id)
        sure = messagebox.askyesno(
            "Delete patient",
            f"Delete {patient['name']} and all {len(patient['transcripts'])} transcript(s)?\n\n"
            "This cannot be undone.",
        )
        if sure:
            database.delete_patient(patient_id)
            self.refresh_table()

    def open_new_patient_window(self):
        NewPatientWindow(self)

    def open_settings_window(self):
        SettingsWindow(self)


# ============================================================
# Pop-up window: create a new patient
# ============================================================
class NewPatientWindow(tk.Toplevel):

    def __init__(self, home_page):
        super().__init__(home_page)
        self.home_page = home_page
        self.title("New Patient")
        self.configure(bg=config.COLOR_CARD, padx=20, pady=16)
        self.resizable(False, False)
        self.grab_set()   # block the main window until this one is closed

        make_label(self, "Create a new patient record", font=config.FONT_HEADING).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        make_label(self, "Full name *").grid(row=1, column=0, sticky="w", pady=4)
        self.name_entry = tk.Entry(self, font=config.FONT_NORMAL, width=34)
        self.name_entry.grid(row=1, column=1, pady=4)
        self.name_entry.focus()

        make_label(self, "Age").grid(row=2, column=0, sticky="w", pady=4)
        self.age_entry = tk.Entry(self, font=config.FONT_NORMAL, width=34)
        self.age_entry.grid(row=2, column=1, pady=4)

        make_label(self, "Gender").grid(row=3, column=0, sticky="w", pady=4)
        self.gender_box = ttk.Combobox(self, values=["Female", "Male", "Other"],
                                       state="readonly", width=32, font=config.FONT_NORMAL)
        self.gender_box.grid(row=3, column=1, pady=4)

        make_label(self, "Notes").grid(row=4, column=0, sticky="nw", pady=4)
        self.notes_box = tk.Text(self, font=config.FONT_NORMAL, width=34, height=4)
        self.notes_box.grid(row=4, column=1, pady=4)

        buttons = tk.Frame(self, bg=config.COLOR_CARD)
        buttons.grid(row=5, column=0, columnspan=2, sticky="e", pady=(12, 0))
        make_button(buttons, "Cancel", self.destroy, config.COLOR_SECONDARY).pack(side="left", padx=6)
        make_button(buttons, "Create Patient", self.save, config.COLOR_ACCENT).pack(side="left")

    def save(self):
        name = self.name_entry.get().strip()
        age = self.age_entry.get().strip()

        if not name:
            messagebox.showwarning("Missing name", "Please enter the patient's name.", parent=self)
            return
        if age and not age.isdigit():
            messagebox.showwarning("Invalid age", "Age must be a whole number.", parent=self)
            return

        database.create_patient(
            name=name,
            age=age,
            gender=self.gender_box.get(),
            notes=self.notes_box.get("1.0", "end").strip(),
        )
        self.home_page.refresh_table()
        self.destroy()


# ============================================================
# Pop-up window: server addresses
# ============================================================
class SettingsWindow(tk.Toplevel):

    def __init__(self, home_page):
        super().__init__(home_page)
        self.home_page = home_page
        self.title("Settings")
        self.configure(bg=config.COLOR_CARD, padx=20, pady=16)
        self.resizable(False, False)
        self.grab_set()

        settings = config.load_settings()

        make_label(self, "Backend server address", font=config.FONT_HEADING).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))

        # Backend laptop (LLM + database)
        make_label(self, "Backend URL").grid(row=2, column=0, sticky="w", pady=4)
        self.llm_entry = tk.Entry(self, font=config.FONT_NORMAL, width=45)
        self.llm_entry.insert(0, settings["backend_url"])
        self.llm_entry.grid(row=2, column=1, pady=4, padx=6)
        make_button(self, "Test", lambda: self.test(self.llm_entry),
                    config.COLOR_SECONDARY).grid(row=2, column=2)

        make_label(self, "Tip: copy the address printed by server.py in the Colab notebook\n"
                         "(e.g. https://xxxx.ngrok-free.dev) into 'Backend URL'.",
                   font=config.FONT_SMALL, color=config.COLOR_MUTED, justify="left").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

        make_button(self, "Save", self.save, config.COLOR_ACCENT).grid(
            row=4, column=2, sticky="e", pady=(12, 0))

    def test(self, entry):
        url = entry.get().strip()
        if api_client.check_server(url):
            messagebox.showinfo("Connected", f"The server at\n{url}\nis reachable.", parent=self)
        else:
            messagebox.showerror("Not reachable", f"Could not reach\n{url}\n\nIs the server running?", parent=self)

    def save(self):
        config.save_settings({
            "backend_url": self.llm_entry.get().strip(),
        })
        self.destroy()
        self.home_page.refresh_table()   # load the patients from the new address
