from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

class Multiply(BaseModel):
  a: int = Field(description="The first number to multiply")
  b: int = Field(description="The second number to multiply")

def mutliply_func(a: int, b: int) -> int:
  return a*b

multiply_tool = StructuredTool.from_function(
  func = mutliply_func,
  name = "Multiply",
  description = "Used for multiplying 2 numbers",
  args_schema = Multiply
)

result = multiply_tool.invoke({ 'a': 2, 'b': 3})

print(result)
print(multiply_tool.name)
print(multiply_tool.description)
print(multiply_tool.args)