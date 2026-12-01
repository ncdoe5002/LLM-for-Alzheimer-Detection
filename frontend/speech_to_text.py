"""
speech_to_text.py - Turn an audio file into a CHAT-annotated transcript, LOCALLY.

This is the same logic as the cookie-theft-transcriber (main.py + pause_detector.py),
but called directly from the GUI instead of through a web server.

    import speech_to_text
    text = speech_to_text.transcribe("recording.wav")

The steps:
    1. Whisper (faster-whisper)  -> the words, with the time each word was said
    2. Silero VAD                -> when the person was speaking vs. silent
    3. Pauses                    -> silent gaps become (.) (..) (...)
    4. CHAT annotation           -> fillers become &uh, repeats get [/], corrections get [//]

The first time you transcribe, Whisper downloads its model (~500 MB) - this happens once.
"""

import re

import numpy as np
import torch
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from silero_vad import load_silero_vad, get_speech_timestamps

SAMPLE_RATE = 16000

# The models are big, so we only load them the first time they are needed
whisper_model = None
vad_model = None


def load_models():
    global whisper_model, vad_model
    if whisper_model is None:
        print("Loading Whisper model (first time only)...")
        whisper_model = WhisperModel("small.en", device="cpu", compute_type="int8")
    if vad_model is None:
        vad_model = load_silero_vad()


# ============================================================
# MAIN FUNCTION - the GUI only calls this one
# ============================================================

def transcribe(audio_path):
    """Audio file in -> CHAT-annotated transcript text out."""
    load_models()
    words = get_words(audio_path)                 # step 1
    speech_intervals = detect_speech(audio_path)  # step 2
    return generate_chat_transcript(words, speech_intervals)   # steps 3 + 4


# ============================================================
# STEP 1 - WHISPER: speech -> words with timestamps
# ============================================================

def get_words(audio_path):
    segments, info = whisper_model.transcribe(
        audio_path,
        word_timestamps=True,
        language="en",
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
        # This hint tells Whisper to KEEP the "um"s and repeats (normally it removes them)
        initial_prompt=(
            "This is a verbatim transcription of spontaneous speech. "
            "Speakers may say um, uh, erm, repeat words, hesitate, "
            "and correct themselves."
        ),
    )
    words = []
    for segment in segments:
        for word in segment.words or []:
            if normalized_token(word.word):
                words.append(word)
    words.sort(key=lambda w: w.start)
    return words


# ============================================================
# STEP 2 - SILERO VAD: when was the person speaking?
# ============================================================

def detect_speech(audio_path):
    audio = decode_audio(audio_path, sampling_rate=SAMPLE_RATE)   # mono, 16 kHz
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("No audio samples detected")

    return get_speech_timestamps(
        torch.from_numpy(audio),
        vad_model,
        sampling_rate=SAMPLE_RATE,
        threshold=0.5,
        min_speech_duration_ms=150,
        min_silence_duration_ms=250,
        speech_pad_ms=50,
        return_seconds=True,
    )   # -> [{"start": 0.5, "end": 2.1}, {"start": 3.0, "end": 4.2}, ...]


# ============================================================
# STEP 3 - PAUSES between speech
# ============================================================

def calculate_pauses(speech_intervals):
    """Gaps of silence -> (.) short, (..) medium, (...) long."""
    pauses = []
    intervals = sorted(speech_intervals, key=lambda x: x["start"])
    for previous, current in zip(intervals, intervals[1:]):
        start, end = previous["end"], current["start"]
        duration = end - start
        if duration < 0.3:
            continue
        if duration < 0.7:
            marker = "(.)"
        elif duration < 1.5:
            marker = "(..)"
        else:
            marker = "(...)"
        pauses.append({"start": start, "end": end, "duration": duration, "marker": marker})
    return pauses


# ============================================================
# STEP 4 - CHAT ANNOTATION
# ============================================================

FILLERS = {"uh", "um", "erm", "ah", "eh", "hmm", "mm"}


def normalized_token(word):
    """' The,' -> 'the'"""
    return re.sub(r"[^\w'-]", "", word.lower()).strip("'-")


def detect_retracings(words):
    """
    Find repeated words/phrases ("the boy the boy" -> [/])
    and likely self-corrections ("the boy the girl" -> [//]).
    Returns {start_index: (span_length, marker)}.
    """
    tokens = [normalized_token(w.word) for w in words]
    results = {}
    i = 0
    n = len(tokens)
    while i < n:
        matched = None
        # Exact repetition - try the longest phrase first
        for size in range(min(6, (n - i) // 2), 0, -1):
            left, right = tokens[i:i + size], tokens[i + size:i + 2 * size]
            if all(left) and left == right:
                matched = (size, "[/]")
                break
        # Self-correction: restarts with the same first word but changes the rest
        if matched is None:
            for size in (3, 2):
                if i + 2 * size > n:
                    continue
                left, right = tokens[i:i + size], tokens[i + size:i + 2 * size]
                if (all(left) and all(right) and left[0] == right[0] and left != right
                        and sum(a == b for a, b in zip(left, right)) >= size - 1):
                    matched = (size, "[//]")
                    break
        if matched is not None:
            results[i] = matched
            i += matched[0] * 2
        else:
            i += 1
    return results


def generate_chat_transcript(words, speech_intervals):
    if not words:
        return ""

    # Put each pause between the two words closest to it
    pause_positions = {}
    for pause in calculate_pauses(speech_intervals):
        center = (pause["start"] + pause["end"]) / 2
        choices = [(abs((words[i - 1].end + words[i].start) / 2 - center), i) for i in range(1, len(words))]
        if choices:
            distance, index = min(choices)
            if distance <= 1.5:
                pause_positions.setdefault(index, []).append(pause["marker"])

    retracings = detect_retracings(words)
    spans_by_end = {start + size: (start, marker) for start, (size, marker) in retracings.items()}

    output = []
    for i, word in enumerate(words):
        if i in spans_by_end:
            output.extend([">", spans_by_end[i][1]])
        if i in pause_positions:
            output.extend(pause_positions[i])
        if i in retracings:
            output.append("<")

        token = normalized_token(word.word)
        if token in FILLERS:
            output.append("&" + token)
        else:
            output.append(word.word.strip())

    if len(words) in spans_by_end:
        output.extend([">", spans_by_end[len(words)][1]])

    text = " ".join(output)
    text = text.replace("< ", "<").replace(" >", ">")
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
