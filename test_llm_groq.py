"""
Step 1b: Test Groq LLM streaming and measure time-to-first-token (TTFT).

What this measures: TTFT is what matters for voice, not total generation time,
because we'll start sending text to TTS the moment the first full sentence
is ready - not after the whole reply finishes.

Setup:
    pip install -r requirements.txt
    python test_llm_groq.py

Compares llama-3.1-8b-instant (fastest) against llama-3.3-70b-versatile
(better reasoning, a bit slower) so you can pick the latency/quality
tradeoff that fits your <2s budget.
"""

import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.environ["GROQ_API_KEY"])

# Keep the system prompt short - fewer input tokens means faster TTFT on top
# of a lower per-request cost against the free tier's rate limits.
SYSTEM_PROMPT = (
    "You are a helpful voice assistant on a phone call. Reply in plain, "
    "natural spoken English only. Keep every reply to 1-3 short sentences, "
    "since it will be read aloud."
)

MODELS = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]

TEST_INPUTS = [
    "Hey, what's a good weekend trip near Chennai?",
    "I'm running late for work, what should I tell my manager?",
    "Can you explain what an API is, like I'm five?",
]


def ask(user_text: str, model: str) -> str:
    start = time.time()
    first_token_time = None
    full_reply = ""

    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        stream=True,
        max_tokens=150,
        temperature=0.7,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            if first_token_time is None:
                first_token_time = time.time()
                print(f"[TTFT: {first_token_time - start:.2f}s]  ", end="")
            print(delta, end="", flush=True)
            full_reply += delta

    total_time = time.time() - start
    print(f"\n[Total generation time: {total_time:.2f}s]\n")
    return full_reply


if __name__ == "__main__":
    for text in TEST_INPUTS:
        print(f'User: "{text}"')
        for model in MODELS:
            print(f"  [{model}]")
            ask(text, model)
