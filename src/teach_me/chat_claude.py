from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()

MODEL = "claude-haiku-5-5"

response = client.messages.create(
    model=MODEL,
    max_tokens=100,
    messages=[
        {
            "role": "user",
            "content": "In one sentence, what is FastAPI?"
        },
    ],
)

print("REPLY:      ", response.content[0].text)
print("STOP REASON:", response.stop_reason)
print("USAGE:      ", response.usage)