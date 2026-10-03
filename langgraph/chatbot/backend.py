# Video used for learning: https://www.youtube.com/watch?v=51Ve2tE3Zns
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Annotated, Literal


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)

    return({"messages" : [response]})

cp = InMemorySaver()

graph = StateGraph(ChatState)

graph.add_node("Chat", chat_node)

graph.add_edge(START, "Chat")
graph.add_edge("Chat", END)

chatbot = graph.compile(checkpointer=cp)