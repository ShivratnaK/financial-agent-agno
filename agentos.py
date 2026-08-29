from agno.agent import Agent
from agno.team.team import Team
from agno.models.groq import Groq
from agno.tools.yfinance import YFinanceTools
from agno.tools.tavily import TavilyTools
from agno.os import AgentOS
from dotenv import load_dotenv
import os

load_dotenv()

web_search_agent = Agent(
    id="web-search-agent",
    name="Web Search Agent",
    role="You search the web for information using Tavily.",
    model=Groq(id="openai/gpt-oss-20b", temperature=0.7,top_p=0.9, max_tokens=700, retries=3, delay_between_retries=6, exponential_backoff=True),
    tools=[TavilyTools(max_tokens=1500, search_depth="basic")],
    instructions="Use the Tavily search tool to find relevant, current information. Provide concise and accurate responses based on the search results.",
    markdown=True,
)

financial_agent = Agent(
    id="financial-agent",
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
financial_team = Team(
    id="financial-team",
    name="Financial Research Team",
    members=[web_search_agent, financial_agent],
    model=Groq(id="openai/gpt-oss-120b", max_tokens=900, retries=3, delay_between_retries=6, exponential_backoff=True),
    instructions=[
        "You lead a team with a Web Search Agent and a Financial Agent.",
        "Decide which member(s) can best answer the user's question and route to them.",
        "Use the Financial Agent for stock prices, fundamentals, and financial analysis.",
        "Use the Web Search Agent for general news, context, or anything not covered by financial data tools.",
        "For questions that need both (e.g. 'latest news and fundamentals for X'), use both members and combine their answers.",
        "Provide concise and accurate responses based on the available data.",
    ],
    markdown=True,
)

agent_os = AgentOS(
    name="Financial Agent OS",
    agents=[
        web_search_agent,
        financial_agent,
    ],
    teams=[
        financial_team,
    ],
    # Allows the standalone chat page (hosted on a different domain) to call
    # this API from the browser. Tighten this to your chat page's exact
    # origin once you know it, e.g. ["https://your-chat-page.onrender.com"]
    cors_allowed_origins=["*"],
)

app = agent_os.get_app()

# Serve the standalone chat UI from the same service, at /chat.
# index.html must sit next to this file in the repo.
from fastapi.responses import FileResponse
import pathlib

_INDEX_PATH = pathlib.Path(__file__).parent / "index.html"

@app.get("/chat")
def serve_chat():
    return FileResponse(_INDEX_PATH)

if __name__ == "__main__":
    agent_os.serve(
        app="agentos:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7777)),
        reload=False,
    )