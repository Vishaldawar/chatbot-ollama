import streamlit as st
import concurrent.futures
import time
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.text_splitter import CharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import ollama

PERSIST_DIRECTORY = "./chroma_db"

# -------------------------------
# Helper: Load multiple URLs in parallel
# -------------------------------
def load_urls_parallel(url_list):
    with concurrent.futures.ThreadPoolExecutor() as executor:
        docs_nested = list(executor.map(lambda u: WebBaseLoader(u).load(), url_list))
    return [item for sublist in docs_nested for item in sublist]  # flatten


# -------------------------------
# Helper: Create vector store once (cached)
# -------------------------------
@st.cache_resource
def build_vectorstore(urls):
    docs_list = load_urls_parallel(urls)
    text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=7500, chunk_overlap=100
    )
    doc_splits = text_splitter.split_documents(docs_list)

    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(
        documents=doc_splits,
        embedding=embedding_model,
        persist_directory=PERSIST_DIRECTORY  # in-memory only
    )
    return vectorstore


# -------------------------------
# Helper: Stream response from Ollama
# -------------------------------
def stream_ollama_response(model_choice, question, retriver=None, url=None):
    import time
    start_time = time.time()
    response_placeholder = st.empty()
    if url:  # Use RAG with URL content
        docs = retriever.get_relevant_documents(question)
        context = "\n".join([doc.page_content for doc in docs])
        prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
    else:  # No URL, ask model directly
        prompt = question

    # Send request to Ollama
    stream = ollama.chat(
        model=model_choice,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )

    streamed_text = ""
    for chunk in stream:
        if "message" in chunk and "content" in chunk["message"]:
            streamed_text += chunk["message"]["content"]
            response_placeholder.text_area(
                "Answer", 
                value=streamed_text, 
                height=300, 
                key=f"chat_response_area_{time.time()}"
            )

    end_time = time.time()
    st.success(f"⏱️ Time taken: {end_time - start_time:.2f} seconds")


# def stream_ollama_response(model_choice, retriever, question, url=None):
#     start_time = time.time()
#     response_placeholder = st.empty()
#     streamed_text = ""

#     if url and url.strip():  
#         # Existing code that handles URL + retrieval
#         # This is where you already read the URL and pass it to the retriever
#         context_docs = retriever.retrieve_from_url(url)
#         prompt = f"Context:\n{context_docs}\n\nQuestion: {question}"
#     else:
#         # No URL — just ask the model directly
#         prompt = question

#     # Stream from Ollama
#     for chunk in ollama.chat(
#         model=model_choice,
#         messages=[{"role": "user", "content": prompt}],
#         stream=True,
#     ):
#         if "message" in chunk and "content" in chunk["message"]:
#             streamed_text += chunk["message"]["content"]
#             response_placeholder.text_area(
#                 "Answer",
#                 value=streamed_text,
#                 height=300,
#                 key=f"chat_response_area_{time.time()}"
#             )

#     end_time = time.time()
#     st.success(f"⏱ Time taken: {end_time - start_time:.2f} seconds")



# -------------------------------
# Streamlit UI
# -------------------------------
st.title("Local RAG with Ollama")
st.write("Enter URLs (one per line) and a question. Data is processed locally.")

urls_input = st.text_area("Enter URLs separated by new lines", height=150)
question = st.text_input("Question")
model_choice = st.selectbox("Choose Model", ["mistral", "llama3", "mistral:7b-instruct-q4"])

if st.button("Query Documents") and question.strip():
    urls_list = [u.strip() for u in urls_input.split("\n") if u.strip()]
    with st.spinner("Processing..."):
        if urls_list != []:
            vectorstore = build_vectorstore(urls_list)
            retriever = vectorstore.as_retriever()
            stream_ollama_response(model_choice, question, retriever)
        else:
            stream_ollama_response(model_choice, question)
