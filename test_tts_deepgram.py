"""
Step 1c: Test Deepgram Aura-2 streaming TTS (English only).

This keeps ONE websocket connection open across all test sentences (the way
the real agent will use it - open once per conversation, reuse for every
agent turn) so we can separate two very different numbers:

  1. Connection setup time (TLS handshake + auth) - paid once per call.
  2. Steady-state TTFB per sentence on an already-open connection - this is
     what actually matters for your <2s per-turn budget once the call is
     underway.

If sentence 1's TTFB is much higher than sentences 2/3, most of the cost is
connection setup (network round-trip to Deepgram), not Aura-2 itself - and
the fix is architectural (keep the connection alive), not a smaller model.

Setup:
    pip install -r requirements.txt
    python test_tts_deepgram.py

Browse other voices at https://developers.deepgram.com/docs/tts-models
and swap MODEL below to compare quality/latency.
"""

import asyncio
import json
import os
import time
import wave

import sounddevice as sd
import websockets
from dotenv import load_dotenv

load_dotenv()

DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
SAMPLE_RATE = 24000
MODEL = "aura-2-asteria-en"

TTS_URL = (
    "wss://api.deepgram.com/v1/speak"
    f"?model={MODEL}&encoding=linear16&sample_rate={SAMPLE_RATE}"
)

TEST_SENTENCES = [
    "Hey, how's it going? I just wanted to check in and see how your day's been so far.",
    "Sure, I can help you with that. Give me just a second to pull up the details.",
    "That's a great question. Let's break it down step by step so it's easy to follow.",
]


async def speak_on_connection(ws, text: str) -> bytes:
    audio_chunks: list[bytes] = []
    first_byte_time = None
    start = time.time()

    await ws.send(json.dumps({"type": "Speak", "text": text}))
    await ws.send(json.dumps({"type": "Flush"}))

    out_stream = sd.RawOutputStream(samplerate=SAMPLE_RATE, dtype="int16", channels=1)
    out_stream.start()

    try:
        async for message in ws:
            if isinstance(message, (bytes, bytearray)):
                if first_byte_time is None:
                    first_byte_time = time.time()
                    print(f"  [TTFB: {first_byte_time - start:.2f}s]", end="", flush=True)
                audio_chunks.append(bytes(message))
                out_stream.write(bytes(message))
            else:
                data = json.loads(message)
                if data.get("type") == "Flushed":
                    break
                if data.get("type") == "Warning":
                    print(f"\n  Warning: {data.get('description')}")
    finally:
        out_stream.stop()
        out_stream.close()

    total_time = time.time() - start
    pcm = b"".join(audio_chunks)
    print(f"  [Total (incl. real-time playback): {total_time:.2f}s, {len(pcm)} bytes audio]")
    return pcm


def save_wav(path: str, pcm_bytes: bytes):
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)  # linear16 = 16-bit samples
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm_bytes)


async def main():
    conn_start = time.time()
    async with websockets.connect(
        TTS_URL,
        additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"},
    ) as ws:
        print(f"Connection established in {time.time() - conn_start:.2f}s "
              f"(one-time cost per call, not per sentence)\n")

        for i, text in enumerate(TEST_SENTENCES):
            print(f'Speaking (sentence {i + 1}/{len(TEST_SENTENCES)}): "{text}"')
            pcm = await speak_on_connection(ws, text)
            out_path = f"output_{i}.wav"
            save_wav(out_path, pcm)
            print(f"  Saved to {out_path}\n")


if __name__ == "__main__":
    asyncio.run(main())
