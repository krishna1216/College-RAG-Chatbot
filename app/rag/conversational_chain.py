from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)

from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)

from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY


# ===== LLM =====
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant"
)


# ===== CREATE CONVERSATIONAL CHAIN =====
def build_conversational_chain(vectorstore):

    # ===== Retriever =====
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # ===== Query Rewriting Prompt =====
    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Given chat history and latest user question "
                "which may reference previous context, "
                "rewrite the question into a standalone question."
            ),

            MessagesPlaceholder("chat_history"),

            ("human", "{input}"),
        ]
    )

    # ===== History Aware Retriever =====
    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        contextualize_q_prompt
    )

    # ===== QA Prompt =====
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a helpful college assistant.

Answer ONLY from the provided context.

If the answer is not in context, say:
"I don't know."
"""
            ),

            MessagesPlaceholder("chat_history"),

            ("human", "{input}"),

            ("system", "Context: {context}")
        ]
    )

    # ===== Question Answer Chain =====
    question_answer_chain = create_stuff_documents_chain(
        llm,
        qa_prompt
    )

    # ===== Final RAG Chain =====
    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain
    )

    # ===== Memory Store =====
    store = {}

    def get_session_history(session_id: str):

        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()

        return store[session_id]

    # ===== Conversational Chain =====
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    return conversational_rag_chain