"""Chunk the airline Q&A data, embed it with MiniLM, and store/search it in ChromaDB.

Build (or rebuild) the vector database:   python rag.py
"""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from load_dataset import DATA_FILE, load_dataset

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION = "airline_qa"

# Other ways customers ask each question, keyed by the row ID in the Excel file.
ALTERNATES_FILE = Path(__file__).parent / "alternate_questions.json"

# Questions we cannot answer (personal bookings, prices...) and what to say instead.
UNAVAILABLE_FILE = Path(__file__).parent / "unavailable_questions.json"

# MiniLM silently ignores text past 256 tokens, so chunks stay safely below that.
MAX_TOKENS = 200


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def get_client():
    return chromadb.PersistentClient(
        path=str(DB_DIR), settings=Settings(anonymized_telemetry=False)
    )


def count_tokens(text):
    return len(get_model().tokenizer.encode(text, truncation=False, verbose=False))


def split_answer(question, answer):
    """Group the answer's sentences into pieces that fit MAX_TOKENS with the question."""
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        candidate = f"{current} {sentence}".strip()
        if current and count_tokens(f"{question}\n{candidate}") > MAX_TOKENS:
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    pieces.append(current)
    return pieces


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_chunks(df, alternates):
    """One chunk per Q&A pair, plus one per alternate phrasing of its question.

    Long answers are split, repeating the question in each piece. Every chunk carries
    its row's full answer, so any phrasing that matches leads to the same reply.
    """
    chunks = []
    for row in df.itertuples():
        pieces = split_answer(row.Question, row.Answer)
        texts = {f"{row.ID}-{n}": f"{row.Question}\n{p}" for n, p in enumerate(pieces, 1)}
        for n, phrasing in enumerate(alternates.get(row.ID, []), 1):
            texts[f"{row.ID}-alt{n}"] = phrasing

        metadata = {
            "row_id": row.ID,
            "category": row.Category,
            "question": row.Question,
            "answer": row.Answer,
            "available": True,
        }
        chunks += [{"id": i, "text": t, "metadata": metadata} for i, t in texts.items()]
    return chunks


def make_unavailable_chunks(groups):
    """One chunk per example of a question we cannot answer, carrying the reply to give."""
    return [
        {
            "id": f"{name}-{n}",
            "text": example,
            "metadata": {"row_id": name, "answer": group["message"], "available": False},
        }
        for name, group in groups.items()
        for n, example in enumerate(group["examples"], 1)
    ]


def data_version():
    """Fingerprint of everything the index is built from; changes when any file changes."""
    digest = hashlib.sha256()
    for path in (DATA_FILE, ALTERNATES_FILE, UNAVAILABLE_FILE, Path(__file__)):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def index_is_current():
    for collection in get_client().list_collections():
        if collection.name == COLLECTION:
            return (collection.metadata or {}).get("data_version") == data_version()
    return False


def embed(texts):
    """Return one normalised 384-number vector per text."""
    return get_model().encode(texts, normalize_embeddings=True).tolist()


def build_index():
    """Recreate the ChromaDB collection from the data files and return the chunk count."""
    chunks = make_chunks(load_dataset(), load_json(ALTERNATES_FILE))
    chunks += make_unavailable_chunks(load_json(UNAVAILABLE_FILE))
    vectors = embed([c["text"] for c in chunks])

    client = get_client()
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        metadata={"data_version": data_version()},
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,  # we supply the MiniLM vectors ourselves
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embeddings=vectors,
    )
    return collection.count()


def search(question, top_k=3):
    """Return up to top_k best matches, best first, each with a score (max 1).

    A match with available=False is a question we cannot answer; its answer says so.
    """
    collection = get_client().get_collection(COLLECTION, embedding_function=None)
    result = collection.query(
        query_embeddings=embed([question]),
        n_results=min(top_k * 10, collection.count()),
        include=["metadatas", "distances"],
    )
    matches = {}
    for meta, distance in zip(result["metadatas"][0], result["distances"][0]):
        # Keep only the best chunk when several come from the same row.
        matches.setdefault(meta["row_id"], {**meta, "score": 1 - distance})
    return list(matches.values())[:top_k]


if __name__ == "__main__":
    print(f"Stored {build_index()} chunks in {DB_DIR}")
