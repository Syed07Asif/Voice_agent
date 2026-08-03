"""
Web UI, Step 1: FastAPI server for the voice agent - base pipeline.

Same pipeline as orchestrator.py (Flux STT -> Groq LLM -> Aura-2 TTS,
logistics persona, context tracking, Groq retry/backoff) but audio comes
from/to a browser tab over a WebSocket instead of your PC's mic/speakers via
sounddevice. Each browser "Start Call" opens a fresh call (its own Flux/
Aura-2 connections, its own conversation history/context) - like a real
phone call starting and ending - rather than one long-running process.

State here is per-WebSocket-connection (local variables inside ws_endpoint),
not module-level globals like orchestrator.py uses - that's the one thing
that HAD to change, not just "ported": a server can have multiple browser
tabs connect, each needs its own isolated call state.

NOT YET PORTED from orchestrator.py: barge-in/interruption, and Deepgram
websocket reconnect-with-backoff. This version processes one turn at a time
(if you start talking while the agent is still speaking, it finishes first)
and a dropped Deepgram connection just ends the call with an error message
rather than reconnecting. Both are the next step once this base pipeline -
the actually-new part, browser audio in/out - is validated.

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
from urllib.parse import quote

load_dotenv()

DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

STT_SAMPLE_RATE = 16000
TTS_SAMPLE_RATE = 24000
LLM_MODEL = "llama-3.3-70b-versatile"
EXTRACT_MODEL = "llama-3.1-8b-instant"
MAX_HISTORY_MESSAGES = 12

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
    "&eot_threshold=0.9"
    f"{KEYTERM_QS}"
)
TTS_MODEL = "aura-2-asteria-en"
TTS_URL = (
    "wss://api.deepgram.com/v1/speak"
    f"?model={TTS_MODEL}&encoding=linear16&sample_rate={TTS_SAMPLE_RATE}"
)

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
