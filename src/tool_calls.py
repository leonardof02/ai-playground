from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionMessage, ChatCompletion
from openai.types.responses import FunctionToolParam, ToolParam
import os
import json
from openai.types.responses.response_input_param import (
    Message,           
    FunctionCallOutput,
    ResponseInputItemParam,
)

def greet(name: str) -> str:
    return f"Hello {name}!"


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

input_list = []

messages: list[ChatCompletionMessageParam] = [
    {
        "role": "user",
        "content": "Puedes saludarme por favor?"
    }]

tools: list[FunctionToolParam] = [
    {
        "type": "function",
        "name": "greet",
        "description": "Greet a user",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the person to greet"
                }
            },
            "required": ["name"],
            "additionalProperties": False
        },
    }
]

response = client.responses.create(
    model=MODEL,
    input="Hello can you greet me please? My name is Leonardo",
    temperature=0.9,
    tools=tools
)

input_list += response.output

for item in response.output:
    if item.type == "function_call":
        if item.name == "greet":
            args = json.loads(item.arguments)["name"]
            result = greet(args)

            f_call_output: FunctionCallOutput = {
                "type" : "function_call_output",
                "call_id" : item.call_id,
                "output" : result
            }

            input_list.append(f_call_output)

response = client.responses.create(
    model=MODEL,
    tools=tools,
    input=input_list,
)

print(response.output[0])