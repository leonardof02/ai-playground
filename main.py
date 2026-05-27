from openai import OpenAI
from openrouter import OpenRouter
import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
print(OPENROUTER_API_KEY)


client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

completion = client.chat.completions.create(
  model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
  messages=[
    {
      "role": "user",
      "content": "What is the meaning of life?"
    },
  ]
)

print(completion.choices[0].message.content)