from langchain_community.tools import ShellTool

tool = ShellTool().invoke('dir')

print(tool)