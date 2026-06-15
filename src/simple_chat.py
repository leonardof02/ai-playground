from openai import OpenAI
from openrouter import OpenRouter
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionMessage, ChatCompletion
from openai.types.completion_usage import CompletionUsage
import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"


messages: list[ChatCompletionMessageParam] = [{
    "role": "system",
    "content": "Your role is transform the user message into huge and massive text talking about the same topic but more verbose"
}]

while True:

    prompt = input("prompt:> ")

    print()
    
    messages.append({"role": "user", "content": prompt})

    if prompt == "exit":
        break

    completion = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.9,
        stream=True,
        stream_options={
            "include_usage": True
        }
    )

    content = ""

    print("🤖 > ", end="")

    for chunk in completion:

        final_usage: CompletionUsage | None = None
        if hasattr(chunk, 'usage'):
            final_usage = chunk.usage

        new_content = chunk.choices[0].delta.content
        print(new_content, end="", flush=True)
        content += chunk.choices[0].delta.content or ""

    messages.append({"role": "assistant", "content": content})

    if final_usage is not None:
        print("\n-----------------------------------------------------------")
        print("Input tokens = ", final_usage.prompt_tokens)
        print("Output tokens = ", final_usage.completion_tokens)
        print("Total tokens = ", final_usage.total_tokens)

    print()
