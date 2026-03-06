import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index
index = faiss.read_index("medical_index.faiss")

# Load stored data
with open("answers.pkl", "rb") as f:
    answers = pickle.load(f)

with open("texts.pkl", "rb") as f:
    texts = pickle.load(f)

print("Medical RAG System Ready")

while True:
    question = input("\nAsk a medical question: ")

    if question.lower() == "exit":
        break

    # Embed question
    q_embedding = model.encode([question])

    # Search vector DB
    D, I = index.search(np.array(q_embedding), k=1)

    best_match = I[0][0]

    print("\nRelevant context:")
    print(texts[best_match])

    print("\nAnswer:")
    print(answers[best_match])