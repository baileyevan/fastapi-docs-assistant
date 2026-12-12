from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen3:8b"

messages = [
    {
        "role": "system",
        "content": "You are a concise assistant. Answer in 1-2 sentences."
    },
]

while True:
    user_text = input("\nyou> ")
    if user_text.strip().lower() in ("quit", "exit"):
        break
    
    messages.append({"role": "user", "content": user_text})
    
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=200,
        reasoning_effort="none",
    )
    
    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})
    
    print(f"bot> {reply}")
    print(f"     [prompt_tokens={response.usage.prompt_tokens}]")