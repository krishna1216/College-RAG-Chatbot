from langchain_community.document_loaders import WebBaseLoader

def load_data(urls):
    docs = []
    for url in urls:
        docs.extend(WebBaseLoader(url).load())
    return docs