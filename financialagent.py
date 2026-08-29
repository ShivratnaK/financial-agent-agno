from dotenv import load_dotenv
load_dotenv()

from agno.agent import Agent
from agno.team.team import Team
from agno.models.groq import Groq
from agno.tools.yfinance import YFinanceTools
from agno.tools.duckduckgo import DuckDuckGoTools
web_search_agent = Agent(
    name="Web Search Agent",
    role="You are a web search agent that can search the web for information using DuckDuckGo.",
    model=Groq(id="openai/gpt-oss-120b", temperature=0.7,top_p=0.9),
    tools=[DuckDuckGoTools()],
    instructions="You are a web search agent that can search the web for information using DuckDuckGo. You can use the DuckDuckGo tool to perform searches and retrieve relevant information. Please provide concise and accurate responses based on the search results.",
    markdown=True,
)

financial_agent = Agent(
    name="Financial Agent",
    role="You are a financial agent that can provide financial information and analysis using YFinance.",
        model=Groq(id="openai/gpt-oss-120b"),
    tools=[YFinanceTools()],
    instructions=[
        "Use table format for all responses.",
        "Provide concise and accurate financial information and analysis based on the available data."
    ],
    markdown=True
)


multi_agent = Team(
    members = [web_search_agent, financial_agent],
    model = Groq(id="openai/gpt-oss-120b"),
    instructions="You are a multi-agent system that can perform web searches and provide financial information and analysis. You can use the web search agent to search the web for information and the financial agent to provide financial information and analysis. Please provide concise and accurate responses based on the available data.",
    markdown=True
)

multi_agent.print_response("please provide info about nvdia stock price and fundamentals")
