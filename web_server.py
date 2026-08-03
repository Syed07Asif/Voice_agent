"""
Web UI: FastAPI server for the voice agent - base pipeline + reconnect.

Same pipeline as orchestrator.py (Flux STT -> Groq LLM -> Aura-2 TTS,
logistics persona, context tracking) but audio comes from/to a browser tab
over a WebSocket instead of your PC's mic/speakers via sounddevice. Each
browser "Start Call" opens a fresh call (its own Flux/Aura-2 connections,
its own conversation history/context) - like a real phone call starting and
ending - rather than one long-running process.

State here is per-WebSocket-connection (local variables/closures inside
ws_endpoint), not module-level globals like orchestrator.py uses - a server
can have multiple browser tabs connect, each needs its own isolated call
state.

Reconnect: only the Deepgram STT/TTS connections are retried with backoff -
the browser's WebSocket to *this* server stays open the whole time, so a
Deepgram blip doesn't visibly end the call. Losing the browser connection
itself (user clicks End Call, or their network drops) ends the call outright
- there's no "reconnect the browser" case, same as hanging up a phone call.

NOT included: barge-in. An earlier version added it (interrupt on Flux's
StartOfTurn, clear Aura-2's buffer, wait for its "Cleared" confirmation) but
had a real bug - that wait had no timeout, and if Aura-2 never sent back a
"Cleared" confirmation (e.g. a turn cancelled before it ever sent Aura-2
anything to clear), the wait hung forever *inside the main Flux receive
loop*, freezing STT processing for the rest of the call. Removed rather than
patched, at the user's request - this version processes one turn at a time.

Setup:
    pip install -r requirements.txt
    uvicorn web_server:app --reload

Then open http://127.0.0.1:8000 in your browser.
"""

import asyncio
import json
import os
import re
import time

import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from groq import (
    AsyncGroq,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from websockets.exceptions import ConnectionClosed, InvalidStatus

load_dotenv()

DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

STT_SAMPLE_RATE = 16000
TTS_SAMPLE_RATE = 24000
LLM_MODEL = "llama-3.3-70b-versatile"
EXTRACT_MODEL = "llama-3.1-8b-instant"
MAX_HISTORY_MESSAGES = 12
MAX_RECONNECT_ATTEMPTS = 5
RECONNECT_BASE_DELAY = 1.0
SESSION_HEALTHY_AFTER = 60

FLUX_URL = (
    "wss://api.deepgram.com/v2/listen"
    "?model=flux-general-en"
    "&encoding=linear16"
    f"&sample_rate={STT_SAMPLE_RATE}"
    "&eot_threshold=0.9"
)
TTS_MODEL = "aura-2-asteria-en"
TTS_URL = (
    "wss://api.deepgram.com/v1/speak"
    f"?model={TTS_MODEL}&encoding=linear16&sample_rate={TTS_SAMPLE_RATE}"
)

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

app = FastAPI()


async def groq_completion_with_retry(groq_client, **kwargs):
    try:
        return await groq_client.chat.completions.create(**kwargs)
    except RateLimitError as e:
        delay = 2.0
        try:
            delay = float(e.response.headers.get("retry-after", delay))
        except Exception:
            pass
        await asyncio.sleep(delay)
        return await groq_client.chat.completions.create(**kwargs)
    except (APIConnectionError, APITimeoutError, InternalServerError):
        await asyncio.sleep(1.0)
        return await groq_client.chat.completions.create(**kwargs)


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


async def extract_slots(transcript, reply, call_context, groq_client, send_event):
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
            await send_event({"type": "context", "data": call_context})
    except Exception:
        pass  # best-effort - a failed extraction just means slower context updates


async def speak_sentence(tts_ws, text, send_event, send_audio):
    t0 = time.time()
    first_byte_time = None
    await tts_ws.send(json.dumps({"type": "Speak", "text": text}))
    await tts_ws.send(json.dumps({"type": "Flush"}))

    async for message in tts_ws:
        if isinstance(message, (bytes, bytearray)):
            if first_byte_time is None:
                first_byte_time = time.time()
                await send_event({"type": "metrics", "tts_ttfb": round(first_byte_time - t0, 2)})
            await send_audio(bytes(message))
        else:
            data = json.loads(message)
            if data.get("type") == "Flushed":
                break


async def handle_turn(transcript, history, call_context, tts_ws, groq_client, send_event, send_audio):
    await send_event({"type": "transcript", "role": "user", "text": transcript})
    history.append({"role": "user", "content": transcript})
    system_prompt = build_system_prompt(call_context)
    messages = [{"role": "system", "content": system_prompt}] + history[-MAX_HISTORY_MESSAGES:]

    t_start = time.time()
    try:
        stream = await groq_completion_with_retry(
            groq_client, model=LLM_MODEL, messages=messages, stream=True,
            max_tokens=150, temperature=0.7,
        )
    except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError):
        apology = "Sorry, I'm having trouble right now, could you say that again?"
        await send_event({"type": "reply_sentence", "text": apology})
        await speak_sentence(tts_ws, apology, send_event, send_audio)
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
            await send_event({"type": "metrics", "llm_ttft": round(first_token_time - t_start, 2)})
        buffer += delta
        full_reply += delta
        while True:
            match = SENTENCE_END_RE.search(buffer)
            if not match:
                break
            sentence, buffer = buffer[:match.end()].strip(), buffer[match.end():]
            if sentence:
                await send_event({"type": "reply_sentence", "text": sentence})
                await speak_sentence(tts_ws, sentence, send_event, send_audio)

    if buffer.strip():
        await send_event({"type": "reply_sentence", "text": buffer.strip()})
        await speak_sentence(tts_ws, buffer.strip(), send_event, send_audio)

    full_reply = full_reply.strip()
    history.append({"role": "assistant", "content": full_reply})
    await send_event({"type": "metrics", "turn_total": round(time.time() - t_start, 2)})

    asyncio.create_task(extract_slots(transcript, full_reply, call_context, groq_client, send_event))


async def run_call(websocket: WebSocket, groq_client, history: list, call_context: dict,
                    send_event, send_audio):
    """One Deepgram (STT+TTS) connection lifetime for this call. Raises on
    connection loss/fatal error so the caller can reconnect - the browser's
    WebSocket (passed in, not opened here) is untouched across reconnects.

    Processes one turn at a time (no barge-in) - if you start talking while
    the agent is still speaking, it finishes speaking before it looks at
    what you said next."""
    attempt = 0
    while True:
        session_start = time.time()
        try:
            async with websockets.connect(
                FLUX_URL, additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"}
            ) as stt_ws, websockets.connect(
                TTS_URL, additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"}
            ) as tts_ws:

                await send_event({"type": "status", "text": "connected"})

                async def browser_to_flux():
                    while True:
                        data = await websocket.receive_bytes()
                        await stt_ws.send(data)

                async def flux_loop():
                    async for message in stt_ws:
                        msg = json.loads(message)
                        if msg.get("type") != "TurnInfo":
                            continue
                        event = msg.get("event")
                        transcript = msg.get("transcript", "")

                        if event == "Update" and transcript.strip():
                            await send_event({"type": "partial", "text": transcript})
                        elif event == "EndOfTurn" and transcript.strip():
                            await handle_turn(
                                transcript.strip(), history, call_context, tts_ws,
                                groq_client, send_event, send_audio,
                            )

                await asyncio.gather(browser_to_flux(), flux_loop())
                return

        except InvalidStatus as e:
            raise RuntimeError(f"Deepgram rejected the connection: {e!r}") from e
        except (ConnectionClosed, OSError, asyncio.TimeoutError) as e:
            if time.time() - session_start > SESSION_HEALTHY_AFTER:
                attempt = 0
            attempt += 1
            if attempt > MAX_RECONNECT_ATTEMPTS:
                raise RuntimeError(
                    f"Giving up after {MAX_RECONNECT_ATTEMPTS} reconnect attempts: {e!r}"
                ) from e
            delay = min(RECONNECT_BASE_DELAY * (2 ** (attempt - 1)), 30)
            await send_event({
                "type": "status",
                "text": f"reconnecting (attempt {attempt}/{MAX_RECONNECT_ATTEMPTS})",
            })
            await asyncio.sleep(delay)


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    send_lock = asyncio.Lock()

    async def send_event(payload: dict):
        async with send_lock:
            await websocket.send_json(payload)

    async def send_audio(data: bytes):
        async with send_lock:
            await websocket.send_bytes(data)

    groq_client = AsyncGroq(api_key=GROQ_API_KEY)
    history: list = []
    call_context = {
        "order_number": None,
        "customer_name": None,
        "issue": None,
        "resolved": False,
    }

    try:
        await run_call(websocket, groq_client, history, call_context, send_event, send_audio)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await send_event({"type": "error", "text": repr(e)})
        except Exception:
            pass


@app.get("/")
async def index():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())
