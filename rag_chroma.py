from __future__ import annotations

import hashlib
import os
from typing import List

import chromadb
import requests


OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "embeddinggemma"
CHAT_MODEL = "gemma4:latest"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "notes"


def get_embedding(texts: list[str]) -> list[list[float]]:
    r = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def make_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def add_document(doc_text: str, source_name: str) -> None:
    collection = get_collection()
    chunks = chunk_text(doc_text)

    if not chunks:
        print("No chunks to add.")
        return

    embeddings = get_embedding(chunks)
    ids = [make_id(f"{source_name}:{i}:{chunk}") for i, chunk in enumerate(chunks)]
    metadatas = [{"source": source_name, "chunk_index": i} for i, _ in enumerate(chunks)]

    collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    print(f"Added {len(chunks)} chunks from {source_name}")


def query_collection(query: str, n_results: int = 5) -> None:
    collection = get_collection()
    query_embedding = get_embedding([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        print(f"\nResult {i}")
        print(f"Source: {meta}")
        print(f"Distance: {dist}")
        print(doc)

def chat_with_model(prompt: str) -> str:
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "stream": False
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def ask_rag(question: str, n_results: int = 4) -> str:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    query_embedding = get_embedding([question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    context_parts = []
    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        source = meta.get("source", "unknown")
        context_parts.append(f"[Source {i}: {source}]\n{doc}")

    context = "\n\n".join(context_parts)

    prompt = f"""Answer the question using only the context below.
            If the answer is not in the context, say you don't know.

            Context:
            {context}

            Question:
            {question}
            """

    return chat_with_model(prompt)

if __name__ == "__main__":
    # sample_text = """
    # Monash Motorsport uses ROS 2 for autonomous vehicle software.
    # The perception stack detects cones and publishes detections.
    # Path planning consumes those detections and generates a drivable path.
    # """
    # add_document(sample_text, "sample_notes.txt")
    # query_collection("What consumes cone detections?")

    question = "What consumes cone detections?"
    answer = ask_rag(question)
    print(answer)