import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key = os.getenv("OPENAI_API_KEY"),
    base_url= os.getenv("OPENAI_BASE_URL"),
)

model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

messages = [
    {
        "role": "system",
        "content":(
            "You are a helpful, friendly voice assistant. "
            "Respond in consice, natural spoken sentences. "
            "Do not use markdown, bullet points, emojis, or formatting symbols. "
        ),
    },
    {
        "role": "user",
        "content": "Explain whty streaming is important for voice bots in two sentences.",
    },
]

print(f"Sending request to OmniRoute (model={model})...\n")
start_time = time.time()
first_token_time = None

stream = client.chat.completions.create(
    model=model,
    messages=messages,
    stream=True,
)

for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        token = chunk.choices[0].delta.content

        if first_token_time is None:
            first_token_time = time.time() - start_time
            print(f"[TTFT: {first_token_time:.3f}s] ->", end="", flush=True)

        print(token, end="",flush=True)

total_time = time.time() - start_time
print(f"\n\n[Total generation time: {total_time:.3f}s]")
