import os 
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

MODEL = "qwen3:8b"

response = client.chat.completions.create(
    model=MODEL,
    max_tokens=100,
    reasoning_effort="none",
    messages=[
        {
            "role": "user",
            "content": "In one sentence, what is FastAPI?"
        },
    ],
)

choice = response.choices[0]
print("REPLY:     ", choice.message.content)
print("STOP REASON:", choice.finish_reason)
print("USAGE:     ", response.usage)