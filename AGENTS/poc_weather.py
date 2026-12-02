from click import prompt
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain import hub 
from dotenv import load_dotenv
import requests

load_dotenv()

llm = ChatOpenAI()

search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city: str) -> str:
  """Fetch the weather for the given city"""
  url = f"https://api.weatherstack.com/current?access_key=evt5w4ogny43gyc46yi8t5gi75gti32&city={city}"

  response = requests.get(url)

  return response.json()

prompt = hub.pull("hwchase17/react")

agent = create_react_agent(
  llm = llm,
  tools = [search_tool, get_weather_data],
  prompt = prompt
)

agent_executor = AgentExecutor(
  agent = agent,
  tools=[search_tool, get_weather_data],
  verbose = True
)

response = agent_executor.invoke({"Find the capital of Madhya Pradesh, than find its current weather condition"})

print(response) # final output