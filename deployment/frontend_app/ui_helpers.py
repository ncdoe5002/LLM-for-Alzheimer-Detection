"""
ui_helpers.py - Small reusable pieces used by every page.

    make_button()        -> a coloured flat button
    make_card()          -> a white box with a border
    ScrollableFrame      -> a frame you can scroll with the mouse wheel
    load_image()         -> open a picture and shrink it to fit
    run_in_background()  -> run slow work without freezing the window
"""

import sys
import threading
import tkinter as tk

from PIL import Image, ImageTk

import config

# On macOS, tk.Button ignores background colours (it always draws a native grey/white
# button), so there we draw buttons as coloured Labels that react to clicks instead.
USE_LABEL_BUTTONS = sys.platform == "darwin"


class LabelButton(tk.Label):
    """A Label that looks and behaves like a flat coloured button (used on Mac)."""

    def __init__(self, parent, text, command, bg, fg, active_bg, **options):
        super().__init__(parent, text=text, bg=bg, fg=fg, **options)
        self._command = command
        self._normal_bg = bg
        self._active_bg = active_bg
        self._state = "normal"
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

    def configure(self, cnf=None, **options):
        # Remember the state and colour so pressing the button can restore them
        if "state" in options:
            self._state = str(options["state"])
            options["cursor"] = options.get("cursor", "hand2" if self._state == "normal" else "arrow")
        for key in ("bg", "background"):
            if key in options:
                self._normal_bg = options[key]
        return super().configure(cnf, **options)

    config = configure

    def _on_press(self, event):
        if self._state == "normal":
            super().configure(bg=self._active_bg)

    def _on_release(self, event):
        if self._state != "normal":
            return
        super().configure(bg=self._normal_bg)
        # Only "click" if the mouse is still over the button when released
        inside = 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        if inside and self._command:
            self._command()


def make_button(parent, text, command, color=config.COLOR_PRIMARY):
    """
    Create a flat coloured button.
    The text is white, except on light buttons (turquoise / lavender),
    where config.BUTTON_TEXT_COLORS picks a darker text colour so it is readable.
    """
    text_color = config.BUTTON_TEXT_COLORS.get(color, "white")
    if USE_LABEL_BUTTONS:
        return LabelButton(
            parent, text, command,
            bg=color, fg=text_color, active_bg=config.COLOR_PRIMARY_DARK,
            disabledforeground="white",
            font=("Segoe UI", 10, "bold"),
            padx=16, pady=7, cursor="hand2",
        )
    return tk.Button(
        parent,
        text=text,
        command=command,
        bg=color,
        fg=text_color,
        activebackground=config.COLOR_PRIMARY_DARK,
        activeforeground="white",
        disabledforeground="white",
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        borderwidth=0,
        padx=16,
        pady=7,
        cursor="hand2",
    )


def disable_button(button):
    """Grey out a button so it cannot be pressed."""
    button.configure(state="disabled", bg=config.COLOR_DISABLED, cursor="arrow")


def make_card(parent):
    """A white panel with a thin border."""
    return tk.Frame(
        parent,
        bg=config.COLOR_CARD,
        highlightbackground=config.COLOR_BORDER,
        highlightthickness=1,
        padx=16,
        pady=12,
    )


def make_label(parent, text, font=config.FONT_NORMAL, color=config.COLOR_TEXT, bg=config.COLOR_CARD, **kwargs):
    """A label with our default font and colours."""
    return tk.Label(parent, text=text, font=font, fg=color, bg=bg, **kwargs)


class ScrollableFrame(tk.Frame):
    """
    A frame with a vertical scrollbar.
    Put your widgets inside  my_scroll_frame.inner  (not the frame itself).
    """

    def __init__(self, parent, bg=config.COLOR_BACKGROUND):
        super().__init__(parent, bg=bg)

        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0)
        scrollbar = tk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)

        # When the inner frame changes size, update the scroll area
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        # Make the inner frame as wide as the canvas
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfig(window_id, width=e.width))
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Mouse wheel scrolling (only while the mouse is over this frame)
        self.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._on_mousewheel))
        self.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120), "units")


class ConfidenceWheel(tk.Canvas):
    """
    A circular percentage wheel, like a progress ring:

        wheel = ConfidenceWheel(parent, "Control", color=config.COLOR_SUCCESS)
        wheel.set_value(72.5)     # fills 72.5% of the ring
        wheel.set_value(None)     # no data -> grey ring showing 0%

    How it is drawn: a grey full circle (the "track"), then a coloured arc on top.
    An arc's "extent" is in degrees, so 100% = 360 degrees.
    """

    def __init__(self, parent, title, color, size=110, bg=config.COLOR_CARD):
        super().__init__(parent, width=size, height=size + 22, bg=bg, highlightthickness=0)
        self.title = title
        self.color = color
        self.size = size
        self.set_value(None)

    def set_value(self, percent):
        self.delete("all")   # clear the old drawing
        pad = 8              # space so the thick line is not cut off
        box = (pad, pad, self.size - pad, self.size - pad)
        ring_width = 10

        # Grey track (full circle)
        self.create_oval(*box, outline=config.COLOR_TRACK, width=ring_width)

        if percent is None:
            text, text_color = "0%", config.COLOR_DISABLED
        else:
            text, text_color = f"{percent:.0f}%", self.color
            if percent > 0:
                # start=90 means "start at the top"; a negative extent goes clockwise
                extent = -359.9 * percent / 100
                self.create_arc(*box, start=90, extent=extent, style="arc",
                                outline=self.color, width=ring_width)

        center = self.size / 2
        self.create_text(center, center, text=text, fill=text_color, font=("Segoe UI", 18, "bold"))
        self.create_text(center, self.size + 10, text=self.title,
                         fill=config.COLOR_TEXT if percent is not None else config.COLOR_MUTED,
                         font=("Segoe UI", 10, "bold"))


def load_image(path, max_width, max_height):
    """
    Open an image file and shrink it so it fits inside max_width x max_height.
    Returns a PhotoImage that tkinter can show.

    IMPORTANT: keep a reference to the returned image (e.g. self.photo = ...),
    otherwise Python deletes it and the picture disappears!
    """
    image = Image.open(path)
    image.thumbnail((max_width, max_height))
    return ImageTk.PhotoImage(image)


def run_in_background(window, work, on_success, on_error):
    """
    Run work() in a separate thread so the window does not freeze.

    When it finishes, on_success(result) or on_error(error) is called.

    Why so complicated? tkinter is NOT allowed to be touched from a second thread.
    So the worker thread only writes its answer into the "outcome" dictionary,
    and the main thread checks that dictionary every 100 ms with window.after().
    """
    outcome = {}

    def worker():                       # runs in the background thread
        try:
            outcome["result"] = work()
        except Exception as error:
            outcome["error"] = error

    def check_if_done():                # runs in the main (window) thread
        if "result" in outcome:
            on_success(outcome["result"])
        elif "error" in outcome:
            on_error(outcome["error"])
        else:
            window.after(100, check_if_done)   # not finished yet, check again soon

    threading.Thread(target=worker, daemon=True).start()
    window.after(100, check_if_done)
