import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load JSON data
with open("medical_data.json", "r") as f:
    data = json.load(f)

texts = []
answers = []

# Prepare data
for item in data:
    text = item["title"] + " " + item["question"]
    texts.append(text)
    answers.append(item["answer"])

# Create embeddings
embeddings = model.encode(texts)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# Save index
faiss.write_index(index, "medical_index.faiss")

# Save answers
with open("answers.pkl", "wb") as f:
    pickle.dump(answers, f)

# Save texts
with open("texts.pkl", "wb") as f:
    pickle.dump(texts, f)

print("Data ingestion complete.")