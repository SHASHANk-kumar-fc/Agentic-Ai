from dataclasses import dataclass
from pathlib import Path


SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst"}
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80


@dataclass
class Chunk:
    text: str
    source_file: str
    product_area: str
    company: str
    chunk_id: int = 0


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[str] = []

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break

    return chunks


def infer_product_area(file_path: str | Path, company_root: str | Path) -> str:
    file_path = Path(file_path)
    company_root = Path(company_root)

    relative = file_path.relative_to(company_root)
    if len(relative.parts) >= 2:
        return relative.parts[0]
    return "general"


def load_corpus(data_dir: str | Path, company: str) -> list[Chunk]:
    company_root = Path(data_dir) / company
    if not company_root.exists() or not company_root.is_dir():
        return []

    files = sorted(path for path in company_root.rglob("*") if path.is_file())
    chunks: list[Chunk] = []
    next_chunk_id = 0

    for file_path in files:
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        text = file_path.read_text(encoding="utf-8")
        if not text.strip():
            continue

        product_area = infer_product_area(file_path, company_root)
        file_chunks = split_into_chunks(text, CHUNK_SIZE, CHUNK_OVERLAP)

        for chunk_text in file_chunks:
            chunks.append(
                Chunk(
                    text=chunk_text,
                    source_file=str(file_path.resolve()),
                    product_area=product_area,
                    company=company,
                    chunk_id=next_chunk_id,
                )
            )
            next_chunk_id += 1

    return chunks


def list_known_companies(data_dir: str | Path) -> list[str]:
    data_path = Path(data_dir)
    if not data_path.exists() or not data_path.is_dir():
        return []

    return sorted(path.name for path in data_path.iterdir() if path.is_dir())
