
import streamlit as st
import os
import faiss
import numpy as np
import ollama
import time
import psutil

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Page configuration
st.set_page_config(
    page_title="Local Document AI Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Local Document AI Assistant")
st.write("Upload a PDF and ask questions about its content.")

# Load embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_embedding_model()


# Extract PDF text with page numbers
def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()

        if page_text and page_text.strip():
            pages.append({
                "page": page_number,
                "text": page_text
            })

    return pages


# Split text into chunks while preserving page numbers
def split_text(pages, chunk_size=500):
    chunks = []

    for page in pages:
        words = page["text"].split()

        for i in range(0, len(words), chunk_size):
            chunk_text = " ".join(words[i:i + chunk_size])

            if chunk_text.strip():
                chunks.append({
                    "page": page["page"],
                    "text": chunk_text
                })

    return chunks


# Create FAISS index
def create_vector_index(chunks):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


# Search relevant document chunks

def search_documents(question, index, chunks, top_k=5):
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, i in zip(scores[0], indices[0]):
        if i >= 0 and score >= 0.35:
            results.append(chunks[i])

    return results


# Ask local Ollama model
def ask_ollama(question, context):
    prompt = f"""
Answer using ONLY the document context.
If the answer is not available, say:
"The document does not contain this information."

Mention the source page number.

Context:
{context[:3000]}

Question: {question}

Answer:
"""
    st.info("Calling local Ollama model...")
    response = ollama.chat(
        model="qwen2.5:1.5b-instruct",
        messages=[
            {"role": "user", "content": prompt}
        ],
        options={
            "num_predict": 64,
            "num_ctx": 2048,
            "temperature": 0
        }
    )

    return response["message"]["content"]


# Sidebar
st.sidebar.header("About")
st.sidebar.write(
    "Upload a PDF to interact with your documents locally."
)

# PDF upload
uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Process PDF"):

        with st.spinner("Extracting document text..."):

            pages = extract_text(uploaded_file)

            if not pages:
                st.error("No readable text found in this PDF.")
                st.stop()

            chunks = split_text(pages)

            if not chunks:
                st.error("No text chunks could be created.")
                st.stop()

            with st.spinner("Creating document embeddings..."):
                index = create_vector_index(chunks)

            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.processed = True
            st.session_state.file_name = uploaded_file.name

        st.success("PDF processed successfully!")

        st.write(f"Total pages with readable text: {len(pages)}")
        st.write(f"Total text chunks: {len(chunks)}")


# Question answering
if st.session_state.get("processed", False):

    st.subheader("Ask Questions About Your Document")

    st.caption(
        f"Currently loaded PDF: {st.session_state.file_name}"
    )

    question = st.text_input("Enter your question:")

    if st.button("Get Answer"):

        if question.strip():
            start_time = time.time()
            process = psutil.Process(os.getpid())

            with st.spinner(
                "Searching document and generating answer..."
            ):

                try:
                    relevant_chunks = search_documents(
                        question,
                        st.session_state.index,
                        st.session_state.chunks
                    )
                    if not relevant_chunks:
                        st.warning(
                            "The document does not contain this information."
                        )
                        st.stop()

                    context_parts = []

                    for chunk in relevant_chunks:
                        context_parts.append(
                            f"[Page {chunk['page']}]\n{chunk['text']}"
                        )

                    context = "\n\n".join(context_parts)
                    answer = ask_ollama(question, context)
                    end_time = time.time()
                    st.subheader("Answer")
                    st.write(answer)

                    response_time = end_time - start_time
                    memory_usage = process.memory_info().rss / (1024 * 1024)

                    st.write(f"Response Time: {response_time:.2f} seconds")
                    st.write(f"Memory Usage: {memory_usage:.2f} MB")

                    st.success("Answer generated successfully!")

                    st.subheader("Source Pages")

                    source_pages = sorted(
                        set(chunk["page"] for chunk in relevant_chunks)
                    )

                    for page in source_pages:
                        st.write(f"📄 Page {page}")

                except Exception as e:
                    st.error(f"Error: {e}")

        else:
            st.warning("Please enter a question.")
