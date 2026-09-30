# Human In The Loop

from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, Command

class State(TypedDict):
  messages: Annotated[list, add_messages]

@tool
def get_phone_price(symbol: str) -> float:
  """Return the current price of all phone of a brand given the phone symbol
  :param symbol: phone symbol
  :return: current price of the phone
  """
  return{"iphone15": 69999.0,
        "iphone16": 79999.0,
        "s25": 74999.0,
        "pixel9": 69999.0 
  }.get(symbol, 0.0)

@tool
def buy_phones(symbol:str, quantity:int, total_price: float) -> str:
  """Buy phones given the phone symbol and quantity"""
  decision = interrupt(f"Approve buying {quantity} of {symbol} phones for ${total_price}")

  if decision == 'yes':
    return f"You bought {quantity} shares of {symbol} for a total price of {total_price}"
  else:
    return "Buying decline"



tools = [get_phone_price, buy_phones]
llm = init_chat_model('google_genai:gemini-3.5-flash-lite')
llm_tool = llm.bind(tools=tools)


def chatbot(state: State):
  msg = llm_tool.invoke(state["messages"])
  return {"messages": [msg]}


memory = MemorySaver

builder = StateGraph(State)
builder.add_node('chatbot', chatbot)
builder.add_node('tools', ToolNode(tools=tools))
builder.add_edge(START, 'chatbot')
builder.add_conditional_edges('chatbot', tools_condition)
builder.add_edge('tools', 'chatbot')
builder.add_edge('chatbot', END)

graph = builder.compile(checkpointer=memory)

config = {configurable: {"thread_id": "buy_thread"}}

# Step 1: user asks price
state = graph.invoke({"messages":[{"role":"user","content":"What is the current price of iphone15?"}]}, config=config)
print(state["messages"][-1].content)

# Step 2: user asks to buy
state = graph.invoke({"messages":[{"role":"user","content":"I want to buy 2 iphone15 phones."}]}, config=config)
print(state["messages"][-1].content)

decision = input(f"Approve (yes/no): ")
graph.invoke(Command(resume=decision), config=config)
print(state["messages"][-1].content)