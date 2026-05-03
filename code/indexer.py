from pathlib import Path
import pickle

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from ingestion import Chunk, list_known_companies, load_corpus


MODEL_NAME = "all-MiniLM-L6-v2"

_EMBEDDER: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(MODEL_NAME)
    return _EMBEDDER


def index_path(index_dir: str | Path, company: str) -> Path:
    return Path(index_dir) / company


def build_index(data_dir: str | Path, index_dir: str | Path, company: str) -> None:
    chunks = load_corpus(data_dir, company)
    if not chunks:
        print(f"Warning: no chunks found for company '{company}'.")
        return

    output_dir = index_path(index_dir, company)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenized_corpus = [chunk.text.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    with (output_dir / "bm25.pkl").open("wb") as handle:
        pickle.dump(bm25, handle)

    embedder = get_embedder()
    texts = [chunk.text for chunk in chunks]
    embeddings = embedder.encode(texts, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)

    vector_index = faiss.IndexFlatIP(embeddings.shape[1])
    vector_index.add(embeddings)
    faiss.write_index(vector_index, str(output_dir / "faiss.index"))

    with (output_dir / "chunks.pkl").open("wb") as handle:
        pickle.dump(chunks, handle)

    print(f"Built index for '{company}' with {len(chunks)} chunks.")


def build_all_indexes(data_dir: str | Path, index_dir: str | Path) -> None:
    for company in list_known_companies(data_dir):
        build_index(data_dir, index_dir, company)


def load_index(
    index_dir: str | Path, company: str
) -> tuple[faiss.Index, BM25Okapi, list[Chunk]] | None:
    company_dir = index_path(index_dir, company)
    faiss_file = company_dir / "faiss.index"
    bm25_file = company_dir / "bm25.pkl"
    chunks_file = company_dir / "chunks.pkl"

    if not (faiss_file.exists() and bm25_file.exists() and chunks_file.exists()):
        return None

    vector_index = faiss.read_index(str(faiss_file))
    with bm25_file.open("rb") as handle:
        bm25 = pickle.load(handle)
    with chunks_file.open("rb") as handle:
        chunks = pickle.load(handle)

    return vector_index, bm25, chunks
