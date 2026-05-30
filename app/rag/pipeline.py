from app.llm.groq_client import ask_groq

def chat(query, vectorstore):
    docs = vectorstore.similarity_search(query, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful college assistant.

Answer ONLY from the context.
If not found, say "I don't know".

Context:
{context}

Question:
{query}
"""
    return ask_groq(prompt)