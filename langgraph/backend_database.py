from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from typing import TypedDict, Annotated
from dotenv import load_dotenv
import sqlite3

load_dotenv()

llm = ChatOllama(model="llama3.2:3b")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)

    return {"messages": [response]}

conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)

cp = SqliteSaver(conn=conn)
graph = StateGraph(ChatState)

graph.add_node("Chat", chat_node)

graph.add_edge(START, "Chat")
graph.add_edge("Chat", END)

chatbot = graph.compile(checkpointer=cp)

def retrieve_all_threads():
    seen = []
    for checkpoint in cp.list(None):
        thread_id = checkpoint.config["configurable"]["thread_id"]
        if thread_id not in seen:
            seen.append(thread_id)

    # cp.list returns newest first; flip to oldest first (the sidebar reverses it again)
    return seen[::-1]