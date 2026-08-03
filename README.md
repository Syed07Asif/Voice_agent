# English voice agent - logistics customer support

Real-time voice agent: Deepgram Flux (STT) + Groq (LLM) + Deepgram Aura-2 (TTS),
all streamed over WebSockets, targeting <2s end-to-end latency. Persona is
logistics customer support with background tracking of order number/issue
across the call (no real backend - it never invents fake tracking data).

Two ways to run it:
- **`orchestrator.py`** - CLI version, talks through your PC's mic/speakers.
  Full-duplex with barge-in (interrupt the agent mid-sentence), and
  reconnect-with-backoff if the STT/TTS connection drops.
- **`web_server.py` + `index.html`** - browser version (FastAPI + WebSocket),
  Start/End Call buttons like a phone call, live transcript + latency
  metrics + tracked context shown on screen. Has Deepgram reconnect-with-
  backoff (ported from the CLI). Does NOT have barge-in - an earlier attempt
  had a real bug (an unbounded wait for a TTS confirmation message could
  hang the whole STT loop) and was removed rather than patched. It
  processes one turn at a time: if you talk while the agent is still
  speaking, it finishes speaking before it looks at what you said next.

## Setup

```bash
python -m venv venv
venv\Scripts\activate      # on macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env
# edit .env and fill in your two API keys
```

Get keys from:
- Deepgram: console.deepgram.com (starts with $200 free credit, no card) - covers both STT (Flux) and TTS (Aura-2)
- Groq: console.groq.com/keys (free, no card)

## Run it

CLI (needs headphones - no acoustic echo cancellation):
```bash
python orchestrator.py
```

Web UI:
```bash
uvicorn web_server:app --reload
```
Then open http://127.0.0.1:8000 in your browser and click Start Conversation.

## Component tests

Standalone scripts for testing/benchmarking each piece in isolation:
```bash
python test_stt_deepgram.py     # speak into your mic, watch latency after each turn
python test_llm_groq.py         # watch time-to-first-token for a few sample prompts
python test_tts_deepgram.py     # generates output_0.wav, output_1.wav, output_2.wav - listen to them
```

## Known limitations

- Deepgram's free tier is a $200 signup credit, not perpetual - it'll start
  costing money once that's used up. Groq's free tier is rate-limited but
  ongoing.
- The LLM (Groq/Llama) has no live internet access - it can be wrong or
  outdated on current events/facts. It reliably knows the actual current
  date (a Llama chat-template quirk), but nothing beyond that.
- English only.
