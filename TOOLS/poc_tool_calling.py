from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
import requests

@tool
def multiply(a: int, b: int) -> int:
  """given 2 numbers a and b , multiply them"""
  return a * b

# 1. Load a lightweight model locally (no API key required for ungated models)
llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256000,
        "temperature": 0.7,
    },
)

# 2. Wrap in ChatHuggingFace to automatically apply the model's chat template
model = ChatHuggingFace(llm=llm)

model_with_tool = model.bind_tools(multiply)

