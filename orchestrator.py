"""
Step 4: Logistics customer support voice agent (English only), CLI version.

Builds on Step 3 (full-duplex + barge-in) with a task-oriented persona:
- SYSTEM_PROMPT_TEMPLATE scripts a light flow (get order number -> get issue
  -> acknowledge + next step -> anything else) instead of open-ended chat.
- The model is explicitly told not to invent tracking statuses/locations/
  dates, since there's no real backend behind this (by design - roleplay
  only, no mock data lookup).
- call_context (order_number, customer_name, issue, resolved) is tracked
  separately from the raw message history, via a small background
  extraction call (EXTRACT_MODEL, cheap/fast) that runs after each turn's
  reply is already playing - so it doesn't add to perceived latency, and
  these key facts survive even once MAX_HISTORY_MESSAGES trims older raw
  turns out of context.

REQUIRES HEADPHONES. There is no acoustic echo cancellation here. Without
headphones, the agent's own voice leaks from your speakers into your mic,
Flux sees that as you talking, and the agent interrupts itself constantly.
With headphones the mic never picks up playback at all, so this is not
optional for testing this file.

Setup:
    pip install -r requirements.txt
    python orchestrator.py

Ctrl+C to stop.
"""

import asyncio
import json
import os
import queue
import re
import threading
import time
from collections import deque

import sounddevice as sd
import websockets
from dotenv import load_dotenv
from groq import AsyncGroq

load_dotenv()

DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

STT_SAMPLE_RATE = 16000
TTS_SAMPLE_RATE = 24000
MIC_BLOCKSIZE = 4000  # ~0.25s chunks at 16kHz
OUTPUT_BLOCKSIZE = 1200  # 50ms at 24kHz - upper bound on barge-in reaction time
LLM_MODEL = "llama-3.3-70b-versatile"
MAX_HISTORY_MESSAGES = 12  # keep last N messages so growing context doesn't slow TTFT

FLUX_URL = (
    "wss://api.deepgram.com/v2/listen"
    "?model=flux-general-en"
    "&encoding=linear16"
    f"&sample_rate={STT_SAMPLE_RATE}"
    "&eot_threshold=0.9"  # max confidence required before declaring a turn over -
    # trades a bit of latency (we have headroom) for not chopping sentences mid-way
)
TTS_MODEL = "aura-2-asteria-en"
TTS_URL = (
    "wss://api.deepgram.com/v1/speak"
    f"?model={TTS_MODEL}&encoding=linear16&sample_rate={TTS_SAMPLE_RATE}"
)

EXTRACT_MODEL = "llama-3.1-8b-instant"  # fast/cheap - only used for background slot extraction

SYSTEM_PROMPT_TEMPLATE = (
    "You are a logistics customer support voice agent on a phone call. Reply in "
    "plain, natural spoken English only. Keep every reply to 1-3 short sentences, "
    "since it will be read aloud.\n\n"
    "Follow this flow, but don't re-ask for anything you already know:\n"
    "1. If you don't know the order or tracking number yet, ask for it.\n"
    "2. If you don't know what's wrong yet, ask what issue they're facing "
    "(e.g. delayed, damaged, missing, wrong address).\n"
    "3. Once you have both, acknowledge the specific issue and order number back "
    "to them, and give a plausible next step (e.g. that it's been logged and the "
    "team will follow up). You do NOT have access to a real tracking system - "
    "never invent a specific status, location, or delivery date as if it were real.\n"
    "4. Ask if there's anything else they need.\n\n"
    "{known_so_far}"
)

EXTRACTION_PROMPT_TEMPLATE = (
    "Given one exchange from a logistics customer support call, output ONLY a "
    "JSON object with exactly these keys: order_number, customer_name, issue, "
    "resolved (true/false). Keep any previously known value if this exchange "
    "didn't mention that field - do not null out known fields.\n"
    "Previously known: {prev_json}\n"
    'Customer said: "{transcript}"\n'
    'Agent replied: "{reply}"\n'
    "JSON:"
)

SENTENCE_END_RE = re.compile(r"([.!?])(\s|$)")
JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

mic_q: "queue.Queue[bytes]" = queue.Queue()
session = {"turn_task": None}
background_tasks: set = set()  # keeps references to fire-and-forget extraction tasks alive

# Output audio ring buffer: producer is the asyncio event loop (via speak_sentence),
# consumer is sounddevice's own audio thread (output_callback). A lock guards both
# sides since they run on different threads. output_clear() is what makes barge-in
# fast - it empties the buffer so the very next audio callback plays silence.
output_buffer: "deque[bytes]" = deque()
output_lock = threading.Lock()


def output_write(data: bytes):
    with output_lock:
        output_buffer.append(data)


def output_clear():
    with output_lock:
        output_buffer.clear()


def mic_callback(indata, frames, time_info, status):
    if status:
        print(status)
    mic_q.put(bytes(indata))


def output_callback(outdata, frames, time_info, status):
    if status:
        print(status)
    needed = len(outdata)
    result = bytearray()
    with output_lock:
        while len(result) < needed and output_buffer:
            chunk = output_buffer.popleft()
            result.extend(chunk)
        if len(result) > needed:
            overflow = bytes(result[needed:])
            output_buffer.appendleft(overflow)
            result = result[:needed]
    if len(result) < needed:
        result.extend(b"\x00" * (needed - len(result)))
    outdata[:] = bytes(result)


async def mic_sender(stt_ws):
    loop = asyncio.get_running_loop()
    while True:
        data = await loop.run_in_executor(None, mic_q.get)
        await stt_ws.send(data)


async def speak_sentence(tts_ws, text: str):
    t0 = time.time()
    first_byte_time = None

    await tts_ws.send(json.dumps({"type": "Speak", "text": text}))
    await tts_ws.send(json.dumps({"type": "Flush"}))

    async for message in tts_ws:
        if isinstance(message, (bytes, bytearray)):
            if first_byte_time is None:
                first_byte_time = time.time()
                print(f'    [TTS TTFB: {first_byte_time - t0:.2f}s] "{text}"')
            output_write(bytes(message))
        else:
            data = json.loads(message)
            if data.get("type") == "Flushed":
                break
            if data.get("type") == "Warning":
                print(f"    TTS warning: {data.get('description')}")


def build_system_prompt(call_context: dict) -> str:
    known_parts = []
    if call_context.get("customer_name"):
        known_parts.append(f"customer name = {call_context['customer_name']}")
    if call_context.get("order_number"):
        known_parts.append(f"order/tracking number = {call_context['order_number']}")
    if call_context.get("issue"):
        known_parts.append(f"issue = {call_context['issue']}")
    if call_context.get("resolved"):
        known_parts.append("issue already acknowledged in this call")

    known_so_far = (
        "Known so far: " + "; ".join(known_parts) + "."
        if known_parts
        else "Known so far: nothing yet - this is the start of the call."
    )
    return SYSTEM_PROMPT_TEMPLATE.format(known_so_far=known_so_far)


async def extract_slots(transcript: str, reply: str, call_context: dict, groq_client):
    """Runs in the background after a turn's reply is already playing - updates
    call_context so key facts (order number, issue) survive even once the raw
    message history window (MAX_HISTORY_MESSAGES) trims older turns away."""
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(
        prev_json=json.dumps(call_context), transcript=transcript, reply=reply
    )
    try:
        completion = await groq_client.chat.completions.create(
            model=EXTRACT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0,
        )
        text = completion.choices[0].message.content or ""
        match = JSON_OBJECT_RE.search(text)
        if not match:
            return
        parsed = json.loads(match.group(0))
        changed = False
        for key in ("order_number", "customer_name", "issue", "resolved"):
            if key in parsed and parsed[key] not in (None, "", "null"):
                if call_context.get(key) != parsed[key]:
                    call_context[key] = parsed[key]
                    changed = True
        if changed:
            print(f"  [context updated: {call_context}]")
    except Exception as e:
        print(f"  [slot extraction skipped: {e}]")


async def handle_turn(transcript: str, history: list, call_context: dict, tts_ws, groq_client):
    print(f"\nUser: {transcript}")
    history.append({"role": "user", "content": transcript})
    system_prompt = build_system_prompt(call_context)
    messages = [{"role": "system", "content": system_prompt}] + history[-MAX_HISTORY_MESSAGES:]

    t_start = time.time()
    stream = await groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        stream=True,
        max_tokens=150,
        temperature=0.7,
    )

    buffer = ""
    full_reply = ""
    first_token_time = None

    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if not delta:
            continue
        if first_token_time is None:
            first_token_time = time.time()
            print(f"  [LLM TTFT: {first_token_time - t_start:.2f}s]")
        buffer += delta
        full_reply += delta

        while True:
            match = SENTENCE_END_RE.search(buffer)
            if not match:
                break
            sentence, buffer = buffer[:match.end()].strip(), buffer[match.end():]
            if sentence:
                await speak_sentence(tts_ws, sentence)

    if buffer.strip():
        await speak_sentence(tts_ws, buffer.strip())

    full_reply = full_reply.strip()
    history.append({"role": "assistant", "content": full_reply})
    print(f"  [Turn generation total: {time.time() - t_start:.2f}s]")

    extraction_task = asyncio.create_task(
        extract_slots(transcript, full_reply, call_context, groq_client)
    )
    background_tasks.add(extraction_task)
    extraction_task.add_done_callback(background_tasks.discard)


async def interrupt_if_active(tts_ws):
    """Cancel any in-flight turn and clear queued/playing audio. Safe to call
    even when nothing is happening - it's a cheap no-op in that case."""
    task = session["turn_task"]
    is_task_active = task is not None and not task.done()
    with output_lock:
        has_queued_audio = len(output_buffer) > 0

    if not is_task_active and not has_queued_audio:
        return

    print("\n[Interrupted]")

    if is_task_active:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    output_clear()

    await tts_ws.send(json.dumps({"type": "Clear"}))
    async for message in tts_ws:
        if isinstance(message, (bytes, bytearray)):
            continue
        data = json.loads(message)
        if data.get("type") == "Cleared":
            break

    session["turn_task"] = None


async def stt_receiver(stt_ws, tts_ws, groq_client, history: list, call_context: dict):
    last_line_len = 0

    async for message in stt_ws:
        msg = json.loads(message)
        msg_type = msg.get("type")

        if msg_type == "Connected":
            print("Connected to Deepgram Flux.")
            continue
        if msg_type == "FatalError":
            print(f"Flux fatal error: {msg}")
            break
        if msg_type != "TurnInfo":
            continue

        event = msg.get("event")
        transcript = msg.get("transcript", "")

        if event == "StartOfTurn":
            await interrupt_if_active(tts_ws)
        elif event == "Update" and transcript.strip():
            text = f"[partial] {transcript}"
            pad = " " * max(0, last_line_len - len(text))
            print(f"\r{text}{pad}", end="", flush=True)
            last_line_len = len(text)
        elif event == "EndOfTurn" and transcript.strip():
            if last_line_len:
                print("\r" + " " * last_line_len + "\r", end="")
                last_line_len = 0
            await interrupt_if_active(tts_ws)  # safety net if StartOfTurn was missed
            session["turn_task"] = asyncio.create_task(
                handle_turn(transcript.strip(), history, call_context, tts_ws, groq_client)
            )


async def main():
    groq_client = AsyncGroq(api_key=GROQ_API_KEY)
    history: list = []
    call_context = {
        "order_number": None,
        "customer_name": None,
        "issue": None,
        "resolved": False,
    }

    print("Connecting to Deepgram Flux (STT) and Aura-2 (TTS)...")
    print("HEADPHONES REQUIRED - see the file docstring for why.\n")

    async with websockets.connect(
        FLUX_URL, additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"}
    ) as stt_ws, websockets.connect(
        TTS_URL, additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"}
    ) as tts_ws:

        out_stream = sd.RawOutputStream(
            samplerate=TTS_SAMPLE_RATE,
            dtype="int16",
            channels=1,
            blocksize=OUTPUT_BLOCKSIZE,
            callback=output_callback,
        )
        out_stream.start()

        with sd.RawInputStream(
            samplerate=STT_SAMPLE_RATE,
            blocksize=MIC_BLOCKSIZE,
            dtype="int16",
            channels=1,
            callback=mic_callback,
        ):
            print("Listening... (Ctrl+C to stop)")
            try:
                await asyncio.gather(
                    mic_sender(stt_ws),
                    stt_receiver(stt_ws, tts_ws, groq_client, history, call_context),
                )
            finally:
                out_stream.stop()
                out_stream.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopping.")
