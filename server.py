"""
Step 2: Full voice agent pipeline (push-to-talk version).

Flow:
  Browser (hold button, speak, release)
    -> records the audio clip, sends it whole over a WebSocket
    -> this server transcribes it (Deepgram)
    -> sends the transcript to Groq for a reply
    -> converts the reply to speech (Sarvam)
    -> sends the audio back over the same WebSocket
    -> browser plays it

This version processes one full utterance at a time (not a continuous
stream) - simpler to get right first. We'll convert this to a continuous
low-latency stream in the optimization phase.

Setup:
    pip install fastapi uvicorn[standard] websockets
    (all other packages should already be installed from Step 1)

Run with:
    uvicorn server:app --reload

Then open this URL in your browser:
    http://127.0.0.1:8000
"""

import os
import base64
import asyncio
import time

import requests
from dotenv import load_dotenv

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from deepgram import DeepgramClient, PrerecordedOptions
from groq import Groq

load_dotenv()

DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
SARVAM_API_KEY = os.environ["SARVAM_API_KEY"]

deepgram = DeepgramClient(DEEPGRAM_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = (
    "You are a helpful voice assistant on a phone call. "
    "Reply ONLY in plain English - do not use Tamil words, Tanglish, or any "
    "other language, regardless of how casual or informal the conversation "
    "gets. Keep every reply to 1-3 short sentences, since it will be read "
    "aloud."
)

app = FastAPI()


def transcribe_audio(audio_bytes: bytes) -> str:
    """Send a full audio clip to Deepgram and get back the transcript."""
    options = PrerecordedOptions(
        model="nova-3",
        language="en",
        smart_format=True,
        filler_words=False,
    )
    response = deepgram.listen.rest.v("1").transcribe_file(
        {"buffer": audio_bytes, "mimetype": "audio/wav"}, options
    )
    return response.results.channels[0].alternatives[0].transcript


def ask_llm(user_text: str) -> str:
    """Send the transcript to Groq and get back a short spoken-style reply."""
    completion = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        max_tokens=150,
    )
    return completion.choices[0].message.content


def synthesize_speech(text: str) -> bytes:
    """Send text to Sarvam and get back WAV audio bytes."""
    url = "https://api.sarvam.ai/text-to-speech"
    headers = {
        "api-subscription-key": SARVAM_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "text": text,
        "target_language_code": "en-IN",
        "speaker": "shubh",
        "model": "bulbul:v3",
        "output_audio_codec": "wav",
    }
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    return base64.b64decode(data["audios"][0])


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Client connected.")
    try:
        while True:
            audio_bytes = await websocket.receive_bytes()
            print(f"Received {len(audio_bytes)} bytes of audio. Transcribing...")

            t_start = time.time()

            transcript = await asyncio.to_thread(transcribe_audio, audio_bytes)
            t_stt = time.time()
            print(f"Transcript: {transcript}")
            print(f"  [STT took {t_stt - t_start:.2f}s]")
            await websocket.send_json({"type": "transcript", "text": transcript})

            if not transcript.strip():
                await websocket.send_json(
                    {"type": "error", "text": "Didn't catch that - try again."}
                )
                continue

            reply_text = await asyncio.to_thread(ask_llm, transcript)
            t_llm = time.time()
            print(f"LLM reply: {reply_text}")
            print(f"  [LLM took {t_llm - t_stt:.2f}s]")
            await websocket.send_json({"type": "reply_text", "text": reply_text})

            reply_audio = await asyncio.to_thread(synthesize_speech, reply_text)
            t_tts = time.time()
            print(f"  [TTS took {t_tts - t_llm:.2f}s]")
            await websocket.send_bytes(reply_audio)

            print(f"  [TOTAL server-side time: {t_tts - t_start:.2f}s]\n")

    except WebSocketDisconnect:
        print("Client disconnected.")

@app.get("/")
async def get_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())