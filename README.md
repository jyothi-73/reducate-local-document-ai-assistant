# Local Document AI Assistant

A local PDF Question Answering Assistant built using Python, Streamlit, FAISS, Sentence Transformers, and Ollama.

## Project Overview
This application allows users to upload a PDF document and ask questions about its content. It retrieves relevant text and generates answers using a locally running language model, along with source page references.

## Technologies Used
- Python
- Streamlit
- Ollama (Qwen 2.5 1.5B)
- Sentence Transformers (all-MiniLM-L6-v2)
- FAISS
- PyPDF
- Pandas
- psutil

## Features
- PDF upload and text extraction
- Document chunking and embedding generation
- Similarity-based retrieval using FAISS
- Local question answering using Ollama
- Source page references
- Response time and memory usage display

## Installation

1. Clone the repository:
   `git clone https://github.com/jyothi-73/reducate-local-document-ai-assistant.git`

2. Navigate to the project folder.

3. Install dependencies:
   `pip install -r requirements.txt`

4. Install Ollama and download the model:
   `ollama pull qwen2.5:1.5b-instruct`

5. Run the application:
   `streamlit run app.py`

## Evaluation
The assistant was evaluated using 25 questions across easy, hard, and unanswerable categories. Top-K = 3 and Top-K = 5 retrieval configurations were compared.

## Future Improvements
- Improve retrieval relevance.
- Reduce hallucinations.
- Optimize response time and memory usage.

## Author
Jyothi
