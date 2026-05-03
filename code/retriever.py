import faiss

from indexer import get_embedder


TOP_K = 5
RRF_K = 60


def bm25_scores(bm25, query: str, n_chunks: int) -> list[tuple[int, float]]:
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    ranked = sorted(
        ((idx, float(score)) for idx, score in enumerate(scores[:n_chunks])),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked


def faiss_scores(
    faiss_index: faiss.Index, embedder, query: str, top_k: int
) -> list[tuple[int, float]]:
    query_vector = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_vector)
    scores, indices = faiss_index.search(query_vector, top_k)

    ranked: list[tuple[int, float]] = []
    for idx, score in zip(indices[0], scores[0]):
        if idx < 0:
            continue
        ranked.append((int(idx), float(score)))
    return ranked


def rrf_fusion(
    bm25_ranked: list[tuple[int, float]],
    faiss_ranked: list[tuple[int, float]],
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}

    for rank, (chunk_idx, _) in enumerate(bm25_ranked):
        fused[chunk_idx] = fused.get(chunk_idx, 0.0) + (1.0 / (k + rank + 1))

    for rank, (chunk_idx, _) in enumerate(faiss_ranked):
        fused[chunk_idx] = fused.get(chunk_idx, 0.0) + (1.0 / (k + rank + 1))

    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


def retrieve(query: str, faiss_index, bm25, chunks, top_k: int = TOP_K):
    embedder = get_embedder()
    bm25_ranked = bm25_scores(bm25, query, len(chunks))
    faiss_ranked = faiss_scores(faiss_index, embedder, query, top_k)
    fused_ranked = rrf_fusion(bm25_ranked, faiss_ranked)

    results = []
    for chunk_idx, score in fused_ranked[:top_k]:
        if 0 <= chunk_idx < len(chunks):
            results.append((chunks[chunk_idx], score))
    return results
