"""Skrip pembangun indeks Hybrid Search (FAISS + BM25) dari dokumen data/raw."""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from datetime import datetime, timezone

# Mencegah hang unduhan hf_xet pada beberapa lingkungan Windows/jaringan
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from pathlib import Path
from typing import Any

from src.text_utils import (
    chunk_text,
    load_documents_from_dir,
    normalize_uinsa_terms,
    tokenize_for_bm25,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


def build_chunks(
    raw_dir: Path,
    chunk_size: int = 250,
    overlap: int = 50,
) -> tuple[list[dict[str, Any]], int]:
    """Membaca dokumen dari raw_dir lalu memecahnya menjadi chunk beserta teks ternormalisasi."""
    documents = load_documents_from_dir(raw_dir)
    if not documents:
        raise ValueError(
            f"Tidak ditemukan dokumen .txt atau .pdf yang valid di {raw_dir}."
        )

    chunks: list[dict[str, Any]] = []
    chunk_id = 0
    for doc in documents:
        doc_chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for local_idx, chunk in enumerate(doc_chunks):
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source": doc["source"],
                    "chunk_index": local_idx,
                    "text": chunk,
                    "normalized_text": normalize_uinsa_terms(chunk, mode="expand"),
                }
            )
            chunk_id += 1

    return chunks, len(documents)


def build_hybrid_index(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_VECTORSTORE_DIR,
    chunk_size: int = 250,
    overlap: int = 50,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Membangun dan menyimpan indeks FAISS, BM25, serta metadata chunk."""
    try:
        import faiss
        import numpy as np
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Dependensi indeks belum lengkap. Pastikan 'faiss-cpu', 'rank-bm25', "
            "'sentence-transformers', dan 'numpy' sudah terinstal."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Memuat dokumen dari %s...", raw_dir)
    chunks, num_docs = build_chunks(raw_dir, chunk_size=chunk_size, overlap=overlap)
    logger.info("Berhasil memproses %d dokumen menjadi %d chunk.", num_docs, len(chunks))

    # 1. Bangun indeks leksikal BM25
    tokenized_corpus = [tokenize_for_bm25(c["normalized_text"]) for c in chunks]
    bm25_index = BM25Okapi(tokenized_corpus)
    bm25_path = output_dir / "bm25_index.pkl"
    with bm25_path.open("wb") as f:
        pickle.dump(
            {
                "bm25": bm25_index,
                "tokenized_corpus": tokenized_corpus,
            },
            f,
        )
    logger.info("Indeks BM25 tersimpan di %s", bm25_path)

    # 2. Bangun indeks vektor padat FAISS (intfloat/multilingual-e5-small memakai prefix 'passage: ')
    logger.info("Memuat model embedding '%s'...", embedding_model_name)
    embedder = SentenceTransformer(embedding_model_name)
    passages = [f"passage: {c['normalized_text']}" for c in chunks]
    embeddings = embedder.encode(
        passages,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)

    faiss_path = output_dir / "faiss_index.bin"
    faiss.write_index(faiss_index, str(faiss_path))
    logger.info(
        "Indeks FAISS tersimpan di %s (dimensi=%d, jumlah_vektor=%d)",
        faiss_path,
        dimension,
        faiss_index.ntotal,
    )

    # 3. Simpan daftar chunk dan metadata indeks
    chunks_path = output_dir / "chunks.json"
    with chunks_path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    meta = {
        "embedding_model": embedding_model_name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "num_documents": num_docs,
        "num_chunks": len(chunks),
        "embedding_dimension": int(dimension),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = output_dir / "index_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info("Pembangunan Hybrid Search Index selesai.")
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Membangun indeks Hybrid Search (FAISS + BM25) untuk UinsaGPT."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Direktori dokumen mentah (.txt / .pdf).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_VECTORSTORE_DIR,
        help="Direktori penyimpanan indeks FAISS & BM25.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250,
        help="Ukuran chunk dalam jumlah kata (default: 250).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
        help="Jumlah kata overlap antar chunk (default: 50).",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help="Nama model SentenceTransformer untuk FAISS.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_hybrid_index(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        embedding_model_name=args.embedding_model,
    )


if __name__ == "__main__":
    main()
