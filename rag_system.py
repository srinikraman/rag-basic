# Mandatory libraries
import faiss
import openai
from pypdf import PdfReader
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize the OpenAI client
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# Load the PDF file
pdf_reader = PdfReader("input/rag_input_1.pdf")
text = ""

for page in pdf_reader.pages:
    text += page.extract_text()

print("Total characters extracted: ", len(text))

# Split the text into chunks
def split_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks
chunks = split_text(text)
print("Total chunks created: ", len(chunks))

#Create embeddings for the text
def get_embedding(text):
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small" # or text-embedding-3-large
    )
    return np.array(response.data[0].embedding, dtype="float32")

embeddings = np.array([get_embedding(chunk) for chunk in chunks])
print("Total embeddings created: ", embeddings.shape)


# Create a FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print("FAISS index created with: ", index.ntotal, "vectors")


# Store the retrived context in a dictionary

def ask_question(query, top_k=3):
    global context_history

    query_embedding = get_embedding(query)
    distances, indices = index.search(np.array([query_embedding]), k=top_k)
    retreived_chunks = [chunks[i] for i in indices[0]]
    retreived_context = "\n".join(retreived_chunks)

    context_history += "\n" + retreived_context #update the context history with the new context
    
    #Send the context history to the LLM
    prompt = f"""
    Answer the question based on the context below and previous conversation history:
    Context: {context_history}
    Question: {query}
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

context_history = ""

# Interactive Q&A loop
print("\n" + "="*60)
print("RAG System - Interactive Q&A")
print("="*60)
print("Type your questions below. Type 'exit' to quit the program.")
print("="*60 + "\n")

while True:
    question = input("Enter your question: ").strip()
    
    # Check if user wants to exit
    if question.lower() == "exit":
        print("\nThank you for using the RAG System. Goodbye!")
        break
    
    # Skip empty questions
    if not question:
        print("Please enter a valid question.\n")
        continue
    
    # Get and display the answer
    try:
        answer = ask_question(question)
        print(f"\nAnswer: {answer}\n")
    except Exception as e:
        print(f"\nError processing question: {e}\n")
