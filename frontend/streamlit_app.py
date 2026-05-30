import streamlit as st
import requests

# ===== Page Config =====
st.set_page_config(
    page_title="College RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 College RAG Chatbot")

st.write("Ask questions about the college website")


# ===== Chat History =====
if "messages" not in st.session_state:
    st.session_state.messages = []


# ===== Show Old Messages =====
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ===== User Input =====
prompt = st.chat_input("Ask something...")


if prompt:

    # show user message
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # ===== API Request =====
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                response = requests.post(
                    "http://127.0.0.1:8000/chat",
                    json={"query": prompt}
                )

                data = response.json()

                answer = data.get("answer", "No response")

            except Exception as e:
                answer = f"Error: {e}"

            st.markdown(answer)

    # save assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )