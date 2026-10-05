# video used for learning: https://www.youtube.com/watch?v=_UuUigoM9MA&list=PLKnIA16_RmvYsvB8qkUQuJmJNuiCUJFPL&index=18

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tool_node, ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv

import numexpr
import sqlite3
import requests
import random
from datetime import datetime

# flow setup
load_dotenv()
llm = ChatOllama(model="qwen3:4b")

search_tools = DuckDuckGoSearchResults()
wiki_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=2000)
)

# Tools
@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression like '12 * (3 + 4)'. Use this for any arithmetic."""
    return str(numexpr.evaluate(expression))


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    r = requests.get(url)
    return r.json()

@tool
def get_datetime() -> str:
    """
    Return current date and time whenever user asks for it.
    Use this when user asks about today's date or time.
    """
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")

@tool
def wkikpedia_lookup(topic: str) -> str:
    """
    Lookup for factual summary when required from wikipedia.
    Pass only name or a short answer, not a full question
    """
    return wiki.run(topic)

tools = [calculator, get_stock_price, get_datetime, wkikpedia_lookup, search_tools]
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    """LLM that may answer or request a tool call
    """
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages" : [response]}

tools_node = ToolNode(tools)

conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
cp = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)

graph.add_node("Chatbot", chat_node)
graph.add_node("tools", tools_node)

graph.add_edge(START, "Chatbot")
graph.add_conditional_edges("Chatbot", tools_condition)
graph.add_edge("tools", "Chatbot")

chatbot = graph.compile(checkpointer=cp)

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in cp.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)