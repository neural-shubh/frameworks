import re
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from backend_rag import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
    thread_has_document,
)

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")


_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)


def clean(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def new_thread_id() -> str:
    return str(uuid.uuid4())


def thread_config(thread_id: str) -> dict:
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "run_name": "chat_turn",
    }


def load_conversation(thread_id: str) -> list[dict]:
    """Rebuild the visible chat history for a thread from the checkpointer."""
    state = chatbot.get_state(config=thread_config(thread_id))
    messages = state.values.get("messages", []) if state and state.values else []
    history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage) and isinstance(msg.content, str):
            text = clean(msg.content)
            if text and not msg.tool_calls:
                history.append({"role": "assistant", "content": text})
    return history


def thread_title(thread_id: str) -> str:
    cache = st.session_state.thread_titles
    if thread_id not in cache:
        first_user = next(
            (m["content"] for m in load_conversation(thread_id) if m["role"] == "user"),
            None,
        )
        if first_user is None:
            return "New chat"  # don't cache: it may get a title once messages exist
        cache[thread_id] = first_user[:40] + ("…" if len(first_user) > 40 else "")
    return cache[thread_id]


def add_thread(thread_id: str):
    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.append(thread_id)


def start_new_chat():
    tid = new_thread_id()
    st.session_state.thread_id = tid
    st.session_state.message_history = []
    add_thread(tid)


def switch_thread(thread_id: str):
    st.session_state.thread_id = thread_id
    st.session_state.message_history = load_conversation(thread_id)



if "thread_id" not in st.session_state:
    st.session_state.thread_id = new_thread_id()
if "message_history" not in st.session_state:
    st.session_state.message_history = []
if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = retrieve_all_threads()
if "thread_titles" not in st.session_state:
    st.session_state.thread_titles = {}
if "ingested" not in st.session_state:
    st.session_state.ingested = {}  # thread_id -> (filename, size) already indexed

add_thread(st.session_state.thread_id)
thread_id = st.session_state.thread_id


with st.sidebar:
    st.title("📄 PDF RAG Chatbot")
    st.caption(f"Thread: `{thread_id[:8]}…`")

    if st.button("➕ New chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    st.divider()
    st.subheader("Document")

    uploaded = st.file_uploader(
        "Upload a PDF for this chat", type=["pdf"], key=f"uploader_{thread_id}"
    )
    if uploaded is not None:
        signature = (uploaded.name, uploaded.size)
        if st.session_state.ingested.get(thread_id) != signature:
            with st.spinner("Indexing PDF…"):
                try:
                    ingest_pdf(uploaded.getvalue(), thread_id, uploaded.name)
                    st.session_state.ingested[thread_id] = signature
                except Exception as exc:
                    st.error(f"Could not index PDF: {exc}")

    if thread_has_document(thread_id):
        meta = thread_document_metadata(thread_id)
        st.success(
            f"**{meta.get('filename')}**\n\n"
            f"{meta.get('documents')} pages · {meta.get('chunks')} chunks"
        )
    else:
        st.info("No PDF indexed for this chat yet.")

    st.divider()
    st.subheader("Past conversations")
    for tid in reversed(st.session_state.chat_threads):
        label = thread_title(tid)
        if st.button(
            ("▶ " if tid == thread_id else "") + label,
            key=f"thread_{tid}",
            use_container_width=True,
        ):
            switch_thread(tid)
            st.rerun()


st.header("Chat with your PDF")

if not thread_has_document(thread_id) and st.session_state.message_history:
    st.warning(
        "This conversation's PDF index isn't loaded (indexes live in memory and are "
        "lost when the app restarts). Re-upload the PDF to ask document questions."
    )

for message in st.session_state.message_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask about your document…")

if user_input:
    st.session_state.message_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        status_box = None
        placeholder = st.empty()
        full_text = ""

        try:
            for chunk, meta in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=thread_config(thread_id),
                stream_mode="messages",
            ):
                if isinstance(chunk, ToolMessage):
                    label = f"🔧 Used `{chunk.name or 'tool'}`"
                    if status_box is None:
                        status_box = st.status(label, state="complete", expanded=False)
                    else:
                        status_box.update(label=label, state="complete")
                elif (
                    isinstance(chunk, AIMessage)
                    and isinstance(chunk.content, str)
                    and chunk.content
                    and meta.get("langgraph_node") == "chat_node"
                ):
                    full_text += chunk.content
                    placeholder.markdown(clean(full_text) + "▌")
        except Exception as exc:
            st.error(
                f"Something went wrong: {exc}\n\n"
                "Check that Ollama is running and that `qwen3:4b` and "
                "`nomic-embed-text` are pulled."
            )

        final_text = clean(full_text)
        placeholder.markdown(final_text or "_(no response)_")

    if final_text:
        st.session_state.message_history.append(
            {"role": "assistant", "content": final_text}
        )
      
    st.rerun() if len(st.session_state.message_history) == 2 else None
