from langchain_community.vectorstores import FAISS

def load_vectorstore(path, embeddings):
    return FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True
    )