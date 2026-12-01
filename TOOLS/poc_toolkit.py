from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
  """Add given two numbers"""
  return a + b

@tool
def multiply(a: int, b: int) -> int:
  """Multiply given two numbers"""
  return a * b

class Mathtoolkit:
  def get_tools(self):
    return [add, multiply]

toolkit = Mathtoolkit()
tools = toolkit.get_tools()
    