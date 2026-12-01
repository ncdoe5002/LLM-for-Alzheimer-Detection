"""
Dataset schema and formatter for picture-description speech classification.

Two model types can be trained from the same dataset:
    - WITH specifiers: transcripts keep their CHAT markers, prompt = base prompt + marker guide
    - WITHOUT specifiers: CHAT markers are removed (plain text), prompt = base prompt only
"""

# Picture context for the Cookie Theft picture (the scenario used in our training data)
COOKIE_THEFT_PICTURE_CONTEXT = (
    "A mother is standing at the kitchen sink washing dishes with water overflowing onto the floor. "
    "A boy standing on a tilting stool is reaching up to steal cookies from a cabinet jar while a girl stands nearby asking for one."
)

# Part 1: base instructions (used by BOTH models)
BASE_PROMPT = (
    "You are a clinical speech-language analyzer for Alzheimer's disease screening.\n"
    "You will be given a picture scenario and a transcript of a patient describing that picture.\n\n"
    "Analyze the patient's linguistic features:\n"
    "- Speech cohesiveness: do the sentences connect logically, or does the speech jump around, repeat itself, or restart?\n"
    "- Word correctness: are the right words used, or are there wrong, vague ('thing', 'stuff') or broken words?\n"
    "- Sentence completion: are the sentences grammatically correct and complete?\n"
    "- Contextual description: how well does the speech describe the scenario (correct details, missing details, off-topic comments)?\n\n"
)

# Part 2: CHAT marker guide (ONLY added for the "with specifiers" model)
CHAT_MARKERS_GUIDE = (
    "The transcript contains CHAT (DementiaBank) transcription markers:\n"
    "- (.) (..) (...) : pauses (short, medium, long). Frequent or long pauses suggest word-finding difficulty.\n"
    "- xxx or xx : unintelligible speech.\n"
    "- [/] : repetition of the previous word or phrase (e.g. 'the boy is [/] is falling').\n"
    "- [//] : self-correction, the patient restarts with different words (e.g. 'the girl [//] the mother is').\n"
    "- &text (e.g. &-uh, &+wa) : fillers and broken or half-spoken words, showing hesitation.\n"
    "- [+ text] or [* text] : linguist notes flagging grammatical errors, wrong words, or naming problems (e.g. [+ gram]).\n"
    "- < > : marks which words a repetition or correction applies to (e.g. '<the boy> [/] the boy is').\n"
    "- Numbers like 1200_3400 : audio timestamps in milliseconds (not speech).\n\n"
)

# Part 3: answer format (used by BOTH models)
RESPONSE_FORMAT = (
    "When asked for a classification, respond with only one word: Control or Dementia.\n"
    "When asked for reasoning or a screening assessment, explain which of these features support your conclusion."
)


def get_system_prompt(use_specifiers):
    """
    Returns the system prompt for the chosen model type.
    IMPORTANT: training and testing must use the same prompt.
    """
    if use_specifiers:
        return BASE_PROMPT + CHAT_MARKERS_GUIDE + RESPONSE_FORMAT
    return BASE_PROMPT + RESPONSE_FORMAT


def create_sample(sample_id, patient_transcript, label, scenario=COOKIE_THEFT_PICTURE_CONTEXT):
    """
    Creates a simple dictionary representing one patient sample.
    """
    return {
        "sample_id": sample_id,
        "scenario": scenario,
        "transcript": patient_transcript,
        "label": label
    }


def build_user_message(transcript, scenario):
    """
    Builds the user message: scenario + transcript.
    Used for BOTH training and testing, so the model always sees the same layout.
    """
    return f"Scenario:\n{scenario}\n\nPatient Transcript:\n{transcript}"


def format_sample_for_llama3(sample, system_prompt):
    """
    Turns one sample dictionary into a Llama 3 chat conversation:
    system prompt -> scenario + patient transcript -> one-word label
    """
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_message(sample["transcript"], sample["scenario"])},
            {"role": "assistant", "content": sample["label"]}
        ]
    }
