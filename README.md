# Step 1: Component tests

English-only real-time voice agent. Stack: Deepgram Flux (STT) + Groq (LLM)
+ Deepgram Aura-2 (TTS), all streamed over WebSockets, target <2s end-to-end
latency.

Before we build the real-time orchestrator, run each piece on its own and
write down the numbers. This tells us where your actual bottleneck is going
to be, on your network, with your voice - not generic benchmarks.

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

## Run each test

```bash
python test_stt_deepgram.py     # speak into your mic, watch latency after each turn
python test_llm_groq.py         # watch time-to-first-token for a few sample prompts
python test_tts_deepgram.py     # generates output_0.wav, output_1.wav, output_2.wav - listen to them
```

## What to record

| Component | Metric | Your number |
|---|---|---|
| STT | Latency from speech-end to final transcript (Flux `EndOfTurn`) | |
| STT | Transcription accuracy on your accent/vocabulary | |
| LLM | Time-to-first-token, `llama-3.1-8b-instant` | |
| LLM | Time-to-first-token, `llama-3.3-70b-versatile` | |
| TTS | Time-to-first-audio-byte | |
| TTS | Voice naturalness (listen to the output_*.wav files) | |

Once you've got these three numbers and are happy with STT/TTS accuracy,
come back and we'll build Step 2: the orchestrator that streams all three
together with sentence-by-sentence TTS so total latency stays under 2s
instead of these numbers just adding up sequentially.

`server.py` currently holds an older push-to-talk prototype from before this
stack decision (Sarvam TTS, prerecorded STT) - it'll be rewritten in Step 2
against the components above, not the free-standing test scripts.
