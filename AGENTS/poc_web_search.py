from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_classic import hub
import requests

search_tool = DuckDuckGoSearchRun()

results = search_tool.invoke("What is the current situation of Genocide in Gaza ?")

llm = ChatOpenAI()

llm.invoke("what is the weather metric of Bengaluru")

# Pull the prompt from the langchain hub
prompt = hub.pull("hwchase17/react") # Pulls the standard react agent prompt

agent = create_react_agent(
  llm = llm,
  tools = [search_tool],
  prompt = prompt
)

agent_executor = AgentExecutor(
  agent = agent,
  tools = [search_tool],
  verbose = True, 
)

