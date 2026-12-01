"""
audio_tools.py - Recording from the microphone and playing audio back.

Uses the "sounddevice" library. Audio is saved as a 16 kHz mono .wav file,
which is what Whisper (speech_to_text.py) works with best.
"""

import os
import sys
import wave
import subprocess

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000   # 16,000 samples per second is what Whisper likes
CHANNELS = 1          # mono


class Recorder:
    """
    A simple microphone recorder.

        recorder = Recorder()
        recorder.start()
        ... the patient speaks ...
        recorder.stop_and_save("speech.wav")
    """

    def __init__(self):
        self.chunks = []        # pieces of audio collected while recording
        self.stream = None
        self.is_recording = False

    def _on_audio(self, data, frames, time, status):
        # sounddevice calls this function many times per second with new audio
        self.chunks.append(data.copy())

    def start(self):
        self.chunks = []
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            callback=self._on_audio,
        )
        self.stream.start()
        self.is_recording = True

    def stop_and_save(self, file_path):
        """Stop recording and write everything to a .wav file."""
        self.stream.stop()
        self.stream.close()
        self.is_recording = False

        if not self.chunks:
            return False

        audio = np.concatenate(self.chunks)
        with wave.open(file_path, "wb") as wav_file:
            wav_file.setnchannels(CHANNELS)
            wav_file.setsampwidth(2)          # int16 = 2 bytes
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(audio.tobytes())
        return True


def play_audio(file_path):
    """
    Play an audio file.
    - .wav files play inside the app.
    - Other formats (.mp3, .m4a ...) open in the computer's default media player.
    """
    if file_path.lower().endswith(".wav"):
        with wave.open(file_path, "rb") as wav_file:
            rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            frames = wav_file.readframes(wav_file.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16)
        if channels > 1:
            audio = audio.reshape(-1, channels)
        sd.play(audio, rate)
    elif sys.platform == "win32":
        os.startfile(file_path)
    elif sys.platform == "darwin":                  # Mac
        subprocess.Popen(["open", file_path])
    else:                                           # Linux
        subprocess.Popen(["xdg-open", file_path])


def stop_audio():
    """Stop whatever is playing."""
    sd.stop()


def get_duration_seconds(file_path):
    """How long a .wav file is, in seconds (returns None for other formats)."""
    if not file_path.lower().endswith(".wav"):
        return None
    with wave.open(file_path, "rb") as wav_file:
        return wav_file.getnframes() / wav_file.getframerate()
