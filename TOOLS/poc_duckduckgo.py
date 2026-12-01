from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun, ShellTool, RequestsGetTool, GmailSendMessage, SlackSendMessage, QuerySQLDataBaseTool

search = DuckDuckGoSearchRun()

result = search.invoke("current status of Mars missions latest updates")

print(result)

