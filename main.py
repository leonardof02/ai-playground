from openai import OpenAI
from openrouter import OpenRouter
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionMessage, ChatCompletion
import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"


messages: list[ChatCompletionMessageParam] = []

while True:

    prompt = input("prompt:> ")

    messages.append({"role": "user", "content": prompt})

    if prompt == "exit":
        break

    completion = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.9,
        stream=True,
    )

    content = ""

    for chunk in completion:
        print(chunk.choices[0].delta)
        content += chunk.choices[0].delta.content or ""

    messages.append({"role": "assistant", "content": content})