"""
Step 1c: Test Sarvam Bulbul TTS and measure request latency.

This uses Sarvam's simple REST endpoint (one request in, full audio back) so
you can validate voice quality and Tamil pronunciation first. In Step 2, for
production we'll switch to Sarvam's WebSocket streaming TTS endpoint, which
gets first-audio-byte latency down to ~sub-250ms instead of waiting for the
whole clip to render.

Setup:
    pip install -r requirements.txt
    cp .env.example .env   # then fill in SARVAM_API_KEY
    python test_tts_sarvam.py

Check docs.sarvam.ai for the current list of speaker names available for
Bulbul v3 - "meera" below is just an example, swap for whichever voice you
like from the playground.
"""

import os
import time
import base64

import requests
from dotenv import load_dotenv

load_dotenv()

SARVAM_API_KEY = os.environ["SARVAM_API_KEY"]
URL = "https://api.sarvam.ai/text-to-speech"


def speak(
    text: str,
    language_code: str = "ta-IN",
    speaker: str = "shubh",
    out_file: str = "output.wav",
):
    headers = {
        "api-subscription-key": SARVAM_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "text": text,
        "target_language_code": language_code,
        "speaker": speaker,
        "model": "bulbul:v3",
        "output_audio_codec": "wav",
    }
    start = time.time()
    response = requests.post(URL, headers=headers, json=payload, timeout=30)
    elapsed = time.time() - start
    response.raise_for_status()

    data = response.json()
    audio_bytes = base64.b64decode(data["audios"][0])

    with open(out_file, "wb") as f:
        f.write(audio_bytes)

    print(f"[Request latency: {elapsed:.2f}s] Saved audio to {out_file}")


if __name__ == "__main__":
    speak(
        "Vanakkam! Naan romba nallaa irukken, neenga eppadi irukkeenga?",
        language_code="ta-IN",
        out_file="output_tamil.wav",
    )
    speak(
        "Hey, just checking the English voice quality too.",
        language_code="en-IN",
        out_file="output_english.wav",
    )
