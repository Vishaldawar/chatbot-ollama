import streamlit as st
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"

def chat_with_ollama(model, messages):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False
    }
    response = requests.post(OLLAMA_URL, json=payload)
    return response.json()["message"]["content"]

st.title("Ollama Chatbot")

if "conversation" not in st.session_state:
    st.session_state.conversation = []

user_input = st.text_input("You:", "")

if st.button("Send") and user_input.strip():
    st.session_state.conversation.append({"role": "user", "content": user_input})
    reply = chat_with_ollama("mistral", st.session_state.conversation)
    st.session_state.conversation.append({"role": "assistant", "content": reply})

# Display conversation
for msg in st.session_state.conversation:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**Ollama:** {msg['content']}")
