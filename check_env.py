import os
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("ANTHROPIC_API_KEY")

if key is None:
    print("Anthropic API key is not set.")
else:
    print(f"Key loaded, starts with {key[:4]}, length: {len(key)}")