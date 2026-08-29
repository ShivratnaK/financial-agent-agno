from dotenv import load_dotenv
load_dotenv()

from agno.agent import Agent
from agno.team.team import Team
from agno.models.groq import Groq
from agno.tools.yfinance import YFinanceTools
from agno.tools.tavily import TavilyTools
web_search_agent = Agent(
    name="Web Search Agent",
    role="You search the web for information using Tavily.",
    model=Groq(id="openai/gpt-oss-20b", temperature=0.7,top_p=0.9, max_tokens=700, retries=3, delay_between_retries=6, exponential_backoff=True),
    tools=[TavilyTools(max_tokens=1500, search_depth="basic")],
    instructions="Use the Tavily search tool to find relevant, current information. Provide concise and accurate responses based on the search results.",
    markdown=True,
)

financial_agent = Agent(
    name="Financial Agent",
    role="You are a financial agent that can provide financial information and analysis using YFinance.",
        model=Groq(id="openai/gpt-oss-120b", max_tokens=900, retries=3, delay_between_retries=6, exponential_backoff=True),
    tools=[YFinanceTools()],
    instructions=[
        "Use table format for all responses.",
        "Provide concise and accurate financial information and analysis based on the available data."
    ],
    markdown=True
)


multi_agent = Team(
    members = [web_search_agent, financial_agent],
    model = Groq(id="openai/gpt-oss-120b", max_tokens=900, retries=3, delay_between_retries=6, exponential_backoff=True),
    instructions="You are a multi-agent system that can perform web searches and provide financial information and analysis. You can use the web search agent to search the web for information and the financial agent to provide financial information and analysis. Please provide concise and accurate responses based on the available data.",
    markdown=True
)

multi_agent.print_response("please provide info about nvdia stock price and fundamentals")