"""
config.py - All the settings for the app live in ONE place.

You can change the Colab server address here, OR inside the app with the
"Settings" button on the home page (those values are saved to settings.json).
"""

import os
import sys
import json

# ------------------------------------------------------------
# Folders and files
# ------------------------------------------------------------
# The folder this file is in (the "frontend" folder)
APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(APP_FOLDER, "settings.json")

# The database code lives in  backend/database/database.py
# Adding that folder to sys.path lets every frontend file simply write:  import database
PROJECT_FOLDER = os.path.dirname(APP_FOLDER)
DATABASE_CODE_FOLDER = os.path.join(PROJECT_FOLDER, "backend", "database")
if DATABASE_CODE_FOLDER not in sys.path:
    sys.path.append(DATABASE_CODE_FOLDER)

# ------------------------------------------------------------
# Default server addresses
# ------------------------------------------------------------
DEFAULT_SETTINGS = {
    # The LLM server running on Google Colab.
    # Colab prints a new public URL every time you start it -> paste it in Settings.
    "llm_url": "",
}

# ------------------------------------------------------------
# Colours and fonts (change these to restyle the whole app)
# ------------------------------------------------------------
# Theme: periwinkle blue + lavender background + turquoise actions (medical app style)

# Page and cards
COLOR_BACKGROUND = "#e9edfc"   # soft lavender-blue page background
COLOR_CARD = "#ffffff"         # white cards
COLOR_BORDER = "#d6ddf8"       # thin card borders

# Text
COLOR_TEXT = "#2b3674"         # dark navy blue
COLOR_MUTED = "#7a86b8"        # grey-blue for less important text

# Buttons
COLOR_PRIMARY = "#5b6ee1"      # periwinkle blue - main buttons (Open, Analyze, View)
COLOR_PRIMARY_DARK = "#4757c9" # darker blue, shown while a button is pressed
COLOR_ACCENT = "#4fd6de"       # turquoise - "create / save" buttons (dark text on top)
COLOR_SECONDARY = "#dde3fb"    # light lavender - Back / Cancel / Settings (blue text on top)
COLOR_DISABLED = "#c9d0ee"     # a button that cannot be pressed yet

# Meaning colours (results)
COLOR_SUCCESS = "#1fb5a8"      # teal - Control
COLOR_SUCCESS_LIGHT = "#dcf7f4"
COLOR_DANGER = "#ef5b72"       # coral red - Dementia / Delete
COLOR_DANGER_LIGHT = "#fde4e8"
COLOR_TRACK = "#e4e8fa"        # empty part of the confidence wheels

# Which text colour goes on top of each button colour
BUTTON_TEXT_COLORS = {
    COLOR_ACCENT: COLOR_TEXT,
    COLOR_SECONDARY: COLOR_PRIMARY,
}

FONT_TITLE = ("Segoe UI", 20, "bold")
FONT_HEADING = ("Segoe UI", 13, "bold")
FONT_NORMAL = ("Segoe UI", 11)
FONT_SMALL = ("Segoe UI", 9)
FONT_MONO = ("Consolas", 11)


def load_settings():
    """Read settings.json. If it does not exist, use the defaults."""
    settings = dict(DEFAULT_SETTINGS)
    if os.path.exists(SETTINGS_FILE):
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            settings.update(json.load(f))
    return settings


def save_settings(settings):
    """Write the settings dictionary to settings.json."""
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
