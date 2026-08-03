"""
Step 5: Robustness (English only), CLI version.

Builds on Step 4 (logistics persona + context tracking) with failure handling
so the session survives things that will genuinely happen in real usage:
- STT/TTS websocket drops (network blip, server restart) -> the whole
  session (both sockets) is torn down and reconnected with exponential
  backoff, while history/call_context are preserved across the reconnect so
  the conversation picks up where it left off.
- Groq rate limits / timeouts / transient 5xx -> retried once with a short
  backoff; if it still fails, the agent speaks a short apology instead of
  crashing, and the turn is skipped rather than losing the whole call.
- Auth errors (bad API key) and "still failing after N reconnect attempts"
  are treated as fatal - retrying those forever would just spam the API - so
  they exit with a clear message instead of retrying silently forever.

A background watchdog task notices when a turn's own asyncio task fails
(e.g. Aura-2 drops mid-sentence) even though that task isn't awaited inline,
and surfaces it so the reconnect logic above actually triggers.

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
from urllib.parse import quote

import sounddevice as sd
import websockets
from dotenv import load_dotenv
from groq import (
    AsyncGroq,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)
from websockets.exceptions import ConnectionClosed, InvalidStatus

load_dotenv()

DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

STT_SAMPLE_RATE = 16000
TTS_SAMPLE_RATE = 24000
MIC_BLOCKSIZE = 4000  # ~0.25s chunks at 16kHz
OUTPUT_BLOCKSIZE = 1200  # 50ms at 24kHz - upper bound on barge-in reaction time
LLM_MODEL = "llama-3.3-70b-versatile"
MAX_HISTORY_MESSAGES = 12  # keep last N messages so growing context doesn't slow TTFT
MAX_RECONNECT_ATTEMPTS = 5  # consecutive failures before giving up entirely
RECONNECT_BASE_DELAY = 1.0  # seconds; doubles each attempt, capped at 30s
SESSION_HEALTHY_AFTER = 60  # seconds of clean operation before resetting the attempt counter

# Words worth biasing recognition toward, since generic STT sometimes mishears
# short/common domain words against similar-sounding ones (e.g. "order" -> "Outlook"/
# "honour"). Keep this list focused - it's a bias, not a whitelist.
KEYTERMS = ["order", "tracking number", "package", "delivery", "shipment", "refund", "replacement"]
KEYTERM_QS = "".join(f"&keyterm={quote(term)}" for term in KEYTERMS)

FLUX_URL = (
    "wss://api.deepgram.com/v2/listen"
    "?model=flux-general-en"
    "&encoding=linear16"
    f"&sample_rate={STT_SAMPLE_RATE}"
    "&eot_threshold=0.9"  # max confidence required before declaring a turn over -
    # trades a bit of latency (we have headroom) for not chopping sentences mid-way
    f"{KEYTERM_QS}"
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
    "since it will be read aloud. Vary your wording naturally between turns rather "
    "than sounding like a fixed script.\n\n"
    "The customer's words come from speech-to-text and are sometimes wrong - a word "
    "may get misheard as something unrelated (e.g. 'order' mis-heard as 'Outlook' or "
    "'honour'). If what they said doesn't quite make sense for a logistics support "
    "call, contains a word that seems out of place, or you're not confident you "
    "understood correctly, say so and ask them to repeat or clarify - do not guess "
    "at what they meant and proceed as if you were sure.\n\n"
    "Otherwise, follow this flow, but don't re-ask for anything you already know:\n"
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


def drain_queue(q: "queue.Queue"):
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


async def groq_completion_with_retry(groq_client, **kwargs):
    """One retry with a short backoff for transient Groq errors. Auth errors
    and anything else are not retried - they won't fix themselves."""
    try:
        return await groq_client.chat.completions.create(**kwargs)
    except RateLimitError as e:
        delay = 2.0
        try:
            delay = float(e.response.headers.get("retry-after", delay))
        except Exception:
            pass
        print(f"\n  [Groq rate limited - retrying in {delay:.1f}s]")
        await asyncio.sleep(delay)
        return await groq_client.chat.completions.create(**kwargs)
    except (APIConnectionError, APITimeoutError, InternalServerError) as e:
        print(f"\n  [Groq transient error ({e!r}) - retrying once]")
        await asyncio.sleep(1.0)
        return await groq_client.chat.completions.create(**kwargs)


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
        completion = await groq_completion_with_retry(
            groq_client,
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

    try:
        stream = await groq_completion_with_retry(
            groq_client,
            model=LLM_MODEL,
            messages=messages,
            stream=True,
            max_tokens=150,
            temperature=0.7,
        )
    except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as e:
        print(f"\n  [LLM still failing after retry ({e!r}) - apologizing and skipping turn]")
        await speak_sentence(tts_ws, "Sorry, I'm having trouble right now, could you say that again?")
        return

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


async def turn_task_watchdog():
    """handle_turn runs as a fire-and-forget task (asyncio.create_task in
    stt_receiver) so a barge-in can interrupt it without blocking the STT
    event loop. That means a failure in it (e.g. Aura-2 dropping mid-sentence)
    would otherwise just sit on the Task object unnoticed. This polls for
    that and re-raises it into the main gather so the reconnect logic in
    run_forever actually sees it."""
    while True:
        await asyncio.sleep(1)
        task = session["turn_task"]
        if task is not None and task.done() and not task.cancelled():
            exc = task.exception()
            if exc is not None:
                raise exc


async def run_session(groq_client, history: list, call_context: dict):
    """One STT+TTS websocket lifetime. Raises on connection loss/fatal error
    so run_forever can decide whether and how to reconnect."""
    session["turn_task"] = None
    drain_queue(mic_q)
    output_clear()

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
                    turn_task_watchdog(),
                )
            finally:
                out_stream.stop()
                out_stream.close()


async def run_forever():
    groq_client = AsyncGroq(api_key=GROQ_API_KEY)
    history: list = []
    call_context = {
        "order_number": None,
        "customer_name": None,
        "issue": None,
        "resolved": False,
    }

    attempt = 0
    while True:
        session_start = time.time()
        try:
            await run_session(groq_client, history, call_context)
            return
        except InvalidStatus as e:
            raise RuntimeError(
                f"Deepgram rejected the connection ({e!r}) - check DEEPGRAM_API_KEY "
                f"and the model names in FLUX_URL/TTS_URL."
            ) from e
        except (ConnectionClosed, OSError, asyncio.TimeoutError) as e:
            if time.time() - session_start > SESSION_HEALTHY_AFTER:
                attempt = 0
            attempt += 1
            if attempt > MAX_RECONNECT_ATTEMPTS:
                raise RuntimeError(
                    f"Giving up after {MAX_RECONNECT_ATTEMPTS} reconnect attempts "
                    f"in a row: {e!r}"
                ) from e
            delay = min(RECONNECT_BASE_DELAY * (2 ** (attempt - 1)), 30)
            print(f"\n[Connection lost: {e!r}]")
            print(f"[Reconnecting in {delay:.0f}s - attempt {attempt}/{MAX_RECONNECT_ATTEMPTS}]")
            await asyncio.sleep(delay)


if __name__ == "__main__":
    try:
        asyncio.run(run_forever())
    except KeyboardInterrupt:
        print("\nStopping.")
    except (AuthenticationError, RuntimeError) as e:
        print(f"\nExiting: {e}")
