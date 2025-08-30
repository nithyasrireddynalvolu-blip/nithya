import fitz  # PyMuPDF
import faiss
import openai
from sentence_transformers import SentenceTransformer
import numpy as np

# Set your OpenAI API key
openai.api_key = "your-openai-api-key"

# Load embedding model
embedder = SentenceTransformer('all-MiniLM-L6-v2')


def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def chunk_text(text, max_tokens=500):
    sentences = text.split('. ')
    chunks = []
    chunk = ""

    for sentence in sentences:
        if len(chunk.split()) + len(sentence.split()) <= max_tokens:
            chunk += sentence + ". "
        else:
            chunks.append(chunk.strip())
            chunk = sentence + ". "
    chunks.append(chunk.strip())
    return chunks


def create_faiss_index(chunks):
    embeddings = embedder.encode(chunks)
    dim = embeddings[0].shape[0]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings


def get_top_k_chunks(question, chunks, index, k=3):
    question_embedding = embedder.encode([question])
    D, I = index.search(np.array(question_embedding), k)
    return [chunks[i] for i in I[0]]


def ask_openai(context, question):
    prompt = f"""You are a helpful AI tutor. Use the following context to answer the question:

Context:
{context}

Question:
{question}

Answer:"""

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",  # or "gpt-4"
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200
    )
    return response['choices'][0]['message']['content']


def main():
    pdf_path = input("Enter path to PDF file: ")
    print("📖 Extracting text from PDF...")
    text = extract_text_from_pdf(pdf_path)

    print("✂ Chunking text...")
    chunks = chunk_text(text)

    print("🔎 Creating FAISS index...")
    index, _ = create_faiss_index(chunks)

    print("✅ Ready to answer questions!")
    while True:
        question = input("\nAsk a question (or type 'exit'): ")
        if question.lower() == 'exit':
            break

        top_chunks = get_top_k_chunks(question, chunks, index)
        context = "\n".join(top_chunks)

        print("🤖 Answering...")
        answer = ask_openai(context, question)
        print(f"\n💡 Answer: {answer}")


if _name_ == "_main_":
    main()