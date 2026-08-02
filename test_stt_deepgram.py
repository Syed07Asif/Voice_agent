"""
Step 1a: Test Deepgram Flux streaming STT from your microphone (English only).

Flux is Deepgram's model built specifically for voice agents: it does
turn-detection itself and hands you a transcript at the same moment it tells
you the user finished talking (the "EndOfTurn" event), instead of firing
separate silence-detection and transcription events like older models did.

What this measures: the gap between "no new words are coming in" and
"EndOfTurn transcript arrived" - a proxy for the network + model latency
Flux itself adds. This is your STT contribution to the overall <2s budget.

Setup:
    pip install -r requirements.txt
    python test_stt_deepgram.py

Speak a few English sentences and watch the console. Ctrl+C to stop.
"""

import asyncio
import json
import os
import queue
import time

import sounddevice as sd
import websockets
from dotenv import load_dotenv

load_dotenv()

DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCKSIZE = 4000  # ~0.25s chunks at 16kHz, smaller = lower latency, more overhead

FLUX_URL = (
    "wss://api.deepgram.com/v2/listen"
    "?model=flux-general-en"
    "&encoding=linear16"
    f"&sample_rate={SAMPLE_RATE}"
    "&eager_eot_threshold=0.5"  # fire an early, lower-confidence EndOfTurn guess
)

audio_q: "queue.Queue[bytes]" = queue.Queue()


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    audio_q.put(bytes(indata))


async def sender(ws):
    loop = asyncio.get_running_loop()
    while True:
        data = await loop.run_in_executor(None, audio_q.get)
        await ws.send(data)


async def receiver(ws):
    last_update_time = None
    last_line_len = 0

    def print_status(text: str):
        nonlocal last_line_len
        pad = " " * max(0, last_line_len - len(text))
        print(f"\r{text}{pad}", end="", flush=True)
        last_line_len = len(text)

    def print_line(text: str):
        nonlocal last_line_len
        pad = " " * max(0, last_line_len - len(text))
        print(f"\r{text}{pad}")
        last_line_len = 0

    async for message in ws:
        msg = json.loads(message)
        msg_type = msg.get("type")

        if msg_type == "Connected":
            print("Connected to Deepgram Flux. Speak into your mic (Ctrl+C to stop)\n")
            continue

        if msg_type == "FatalError":
            print(f"Fatal error: {msg}")
            break

        if msg_type != "TurnInfo":
            continue

        event = msg.get("event")
        transcript = msg.get("transcript", "")

        if event in ("Update", "EagerEndOfTurn"):
            last_update_time = time.time()
            tag = "eager" if event == "EagerEndOfTurn" else "partial"
            print_status(f"[{tag}] {transcript}")
        elif event == "TurnResumed":
            print_line("[resumed - eager guess was wrong, user kept talking]")
        elif event == "EndOfTurn":
            now = time.time()
            latency = (now - last_update_time) if last_update_time else None
            last_update_time = None
            lat_str = f"{latency:.2f}s" if latency is not None else "n/a"
            print_line(f"[FINAL] {transcript}")
            print(f"  (latency since last partial: {lat_str}, "
                  f"end_of_turn_confidence={msg.get('end_of_turn_confidence')})\n")


async def main():
    async with websockets.connect(
        FLUX_URL,
        additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"},
    ) as ws:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCKSIZE,
            dtype="int16",
            channels=CHANNELS,
            callback=audio_callback,
        ):
            await asyncio.gather(sender(ws), receiver(ws))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopping.")
