import streamlit as st
from backend_tools import chatbot, llm, retrieve_all_threads  # <- change to your tools backend's filename
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
 
# creating utility functions
def generate_thread_id():
    return str(uuid.uuid4())
 
def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []
 
def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)
 
def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])
 
def to_display_history(messages):
    # keep only what the user should see: their messages and the assistant's text replies
    # (skips raw tool output and the empty AI messages that only carry tool calls)
    history = []
    for msg in messages:
        if isinstance(msg, ToolMessage) or not msg.content:
            continue
        role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
        history.append({'role': role, 'content': msg.content})
    return history
 
def generate_title(first_message):
    fallback = first_message.strip()[:30] or 'New chat'
    try:
        prompt = (
            "Write a short title (maximum 5 words) for a chat that starts with the "
            "message below. Reply with only the title, no quotes, no punctuation.\n\n"
            f"Message: {first_message}"
        )
        title = llm.invoke(prompt).content.strip().split('\n')[0].strip('"\'. ')
        return title[:40] if title else fallback
    except Exception:
        return fallback
 
def get_title(thread_id):
    # use cached title if we have one, otherwise derive it from the first stored message
    if thread_id not in st.session_state['chat_titles']:
        msgs = load_conversation(thread_id)
        if not msgs:
            return 'New chat'
        st.session_state['chat_titles'][thread_id] = msgs[0].content.strip()[:30] or 'New chat'
    return st.session_state['chat_titles'][thread_id]
 
 
# defining session state
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []
 
if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()
 
if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()
 
if 'chat_titles' not in st.session_state:
    st.session_state['chat_titles'] = {}
 
add_thread(st.session_state['thread_id'])
 
# Sidebar
st.sidebar.title('Vyra')
 
if st.sidebar.button('New chat'):
    reset_chat()
 
st.sidebar.header('Conversations')
 
for thread_id in st.session_state['chat_threads'][::-1]:
    title = get_title(thread_id)
    if st.sidebar.button(title, key=f'thread_{thread_id}'):
        st.session_state['thread_id'] = thread_id
        st.session_state['message_history'] = to_display_history(load_conversation(thread_id))
 
 
# main UI
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
 
user_input = st.chat_input('Type here')
 
if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.markdown(user_input)
 
    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}
 
    with st.chat_message("assistant"):
        # small line above the answer that shows which tool(s) ran
        tool_note = st.empty()
        used_tools = []
 
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            ):
                if isinstance(message_chunk, ToolMessage):
                    # a tool just finished running - show its name, never its raw output
                    name = getattr(message_chunk, 'name', None) or 'tool'
                    if name not in used_tools:
                        used_tools.append(name)
                    tool_note.caption('🔧 Used: ' + ', '.join(used_tools))
                elif isinstance(message_chunk, AIMessage) and message_chunk.content:
                    # yield only assistant text (tool-call chunks have empty content)
                    yield message_chunk.content
 
        ai_message = st.write_stream(ai_only_stream())
 
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
 
    # name the chat after its first message, then refresh the sidebar
    if st.session_state['thread_id'] not in st.session_state['chat_titles']:
        st.session_state['chat_titles'][st.session_state['thread_id']] = generate_title(user_input)
        st.rerun()
 