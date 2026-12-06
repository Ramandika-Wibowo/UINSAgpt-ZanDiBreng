"""Engine inferensi UinsaGPT: Hybrid RAG (FAISS + BM25 RRF) & Fine-Tuned IndoT5-base."""

from __future__ import annotations

import json
import logging
import math
import os
import pickle
import re

# Mencegah hang unduhan hf_xet pada beberapa lingkungan Windows/jaringan
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from collections import Counter
from pathlib import Path
from typing import Any

from src.text_utils import (
    NO_INFO_RESPONSE,
    chunk_text,
    clean_text,
    format_indot5_prompt,
    load_documents_from_dir,
    normalize_uinsa_terms,
    tokenize_for_bm25,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "uinsagpt_model"
DEFAULT_VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


class _SimpleBM25:
    """Implementasi Okapi BM25 ringan tanpa dependensi eksternal untuk fallback Mock Mode."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for doc in corpus:
            freq = Counter(doc)
            self.doc_freqs.append(freq)
            self.doc_lens.append(len(doc))
            for term in freq:
                df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 1.0
        self.idf: dict[str, float] = {
            term: math.log((self.corpus_size - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores: list[float] = []
        for idx, freq in enumerate(self.doc_freqs):
            doc_len = self.doc_lens[idx]
            score = 0.0
            for token in query_tokens:
                if token not in freq:
                    continue
                tf = freq[token]
                idf = self.idf.get(token, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores.append(score)
        return scores


def _has_finetuned_model(model_dir: Path) -> bool:
    """Memeriksa apakah direktori model berisi config.json dan file bobot IndoT5."""
    if not model_dir.exists() or not model_dir.is_dir():
        return False
    if not (model_dir / "config.json").is_file():
        return False

    weight_patterns = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    if any((model_dir / fname).is_file() for fname in weight_patterns):
        return True

    return any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))


_GREETING_RE = re.compile(
    r"^(?:halo|hai|hello|hi|assalamu'?alaikum|salam|selamat\s+(?:pagi|siang|sore|malam)|permisi|p)\b[\s!.,?]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^(?:terima\s*kasih|makasih|thanks|thank\s+you|syukron|oke\s+makasih|ok\s+terima\s*kasih)\b[\s!.,?]*$",
    re.IGNORECASE,
)
_IDENTITY_RE = re.compile(
    r"^(?:siapa\s+kamu|kamu\s+siapa|kamu\s+bisa\s+apa|apa\s+itu\s+uinsagpt|perkenalkan\s+dirimu)\b[\s!.,?]*$",
    re.IGNORECASE,
)
_FOLLOWUP_RE = re.compile(
    r"\b(?:kalau|lalu|terus|trus|bagaimana\s+dengan|gimana\s+dengan|di\s+sana|di\s+situ|tersebut|alamatnya|prodinya|lokasinya|biayanya|syaratnya|kontaknya)\b",
    re.IGNORECASE,
)


def _handle_chitchat(question: str) -> str | None:
    """Menangani sapaan, ucapan terima kasih, dan pertanyaan identitas secara natural."""
    q = question.strip()
    if _GREETING_RE.match(q):
        return (
            "Halo! Saya **UinsaGPT**, asisten informasi Universitas Islam Negeri Sunan Ampel (UINSA) Surabaya. "
            "Saya siap membantu menjawab pertanyaan seputar pimpinan & profil UINSA, alamat Kampus 1 Ahmad Yani "
            "dan Kampus 2 Gunung Anyar, daftar fakultas & program studi, jalur PMB, sistem UKT, beasiswa, "
            "layanan digital (MyUINSA/SIAKAD/SINAU/Digilib/Tarisa), fasilitas kampus, serta UKM/UKK. "
            "Ada yang ingin Anda tanyakan?"
        )
    if _THANKS_RE.match(q):
        return "Sama-sama! Silakan tanyakan lagi kapan saja jika ada informasi lain seputar UINSA Surabaya yang ingin Anda ketahui."
    if _IDENTITY_RE.match(q):
        return (
            "Saya **UinsaGPT**, chatbot tanya-jawab berbasis **Fine-Tuned IndoT5-base** dan **Hybrid RAG (FAISS + BM25)** "
            "yang dirancang khusus untuk membantu menjawab informasi resmi seputar **UINSA Surabaya** secara akurat "
            "berdasarkan dokumen referensi."
        )
    return None


def _enrich_followup_query(
    question: str,
    chat_history: list[dict[str, Any]] | None,
) -> str:
    """Memperkaya pertanyaan lanjutan yang singkat/ambigu dengan topik pertanyaan user sebelumnya."""
    if not chat_history:
        return question
    words = question.split()
    if len(words) > 7 and not _FOLLOWUP_RE.search(question):
        return question

    if not (_FOLLOWUP_RE.search(question) or len(words) <= 3):
        return question

    prev_user_msgs = [
        m.get("content", "").strip()
        for m in chat_history
        if m.get("role") == "user" and m.get("content", "").strip() != question.strip()
    ]
    if not prev_user_msgs:
        return question

    last_user_q = prev_user_msgs[-1]
    if _handle_chitchat(last_user_q) is not None:
        return question
    return f"{last_user_q} {question}"


def _clean_generated_answer(text: str) -> str:
    """Merapikan artefak spasi dan tanda baca hasil decode tokenizer IndoT5."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return NO_INFO_RESPONSE

    # Perbaiki spasi di sekitar tanda kurung akibat perilaku tokenizer IndoT5, mis. 'Teknologi( FST)'
    cleaned = re.sub(r"([A-Za-z0-9])\s*\(\s*([^()]+?)\s*\)", r"\1 (\2)", cleaned)
    # Hapus tanda baca berulang seperti ',,,,,,' atau '((('
    cleaned = re.sub(r"([,;:])(?:\s*\1)+", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\(", "(", cleaned)
    # Hapus spasi sebelum tanda baca akhir/pemisah dan rapikan spasi setelahnya (jaga https://)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;])([^\s\d.,;:!?)\"'])", r"\1 \2", cleaned)
    cleaned = re.sub(r":(?!//)([^\s\d.,;:!?)\"'])", r": \1", cleaned)
    # Bersihkan sisa karakter pembuka/penutup rusak di tepi string
    cleaned = cleaned.lstrip(" ,;:-.")
    cleaned = re.sub(r"[\s,;:\-(]+$", "", cleaned).strip()

    if not cleaned:
        return NO_INFO_RESPONSE
    if cleaned.rstrip(". ").lower() == NO_INFO_RESPONSE.rstrip(". ").lower():
        return NO_INFO_RESPONSE
    return cleaned


class UinsaGPTEngine:
    """Mesin tanya-jawab UINSA berbasis Hybrid RAG (FAISS + BM25) dan IndoT5-base."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        vectorstore_dir: str | Path = DEFAULT_VECTORSTORE_DIR,
        raw_dir: str | Path = DEFAULT_RAW_DIR,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        force_mock: bool = False,
        rrf_k: int = 60,
        chunk_size: int = 250,
        chunk_overlap: int = 50,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.vectorstore_dir = Path(vectorstore_dir)
        self.raw_dir = Path(raw_dir)
        self.embedding_model_name = embedding_model_name
        self.rrf_k = rrf_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # State model generatif
        self.is_mock_mode: bool = True
        self.model_status_reason: str = ""
        self.tokenizer: Any = None
        self.model: Any = None
        self.device: str = "mock"
        self._torch: Any = None

        # State retriever
        self.retriever_mode: str = "uninitialized"
        self.chunks: list[dict[str, Any]] = []
        self.bm25_index: Any = None
        self.faiss_index: Any = None
        self.embedder: Any = None

        self._load_generator(force_mock=force_mock)
        self._load_retriever()

    def _load_generator(self, force_mock: bool) -> None:
        """Memuat model fine-tuned IndoT5 atau fallback otomatis ke Mock Mode."""
        if force_mock:
            self.is_mock_mode = True
            self.device = "mock"
            self.model_status_reason = "Mock Mode diaktifkan secara manual."
            return

        if not _has_finetuned_model(self.model_dir):
            self.is_mock_mode = True
            self.device = "mock"
            self.model_status_reason = (
                f"Bobot model belum ditemukan di '{self.model_dir}'. "
                "Menggunakan Mock Mode otomatis."
            )
            logger.warning(self.model_status_reason)
            return

        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            self.model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_dir))
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            self.model.eval()
            self.is_mock_mode = False
            self.model_status_reason = f"Model Fine-Tuned IndoT5 aktif ({self.device.upper()})."
            logger.info(self.model_status_reason)
        except Exception as exc:
            self.is_mock_mode = True
            self.device = "mock"
            self.tokenizer = None
            self.model = None
            self.model_status_reason = (
                f"Gagal memuat model fine-tuned ({exc}); fallback ke Mock Mode."
            )
            logger.exception(self.model_status_reason)

    def _load_retriever(self) -> None:
        """Memuat indeks Hybrid FAISS + BM25, atau fallback ke demo retriever dari data/raw."""
        faiss_path = self.vectorstore_dir / "faiss_index.bin"
        bm25_path = self.vectorstore_dir / "bm25_index.pkl"
        chunks_path = self.vectorstore_dir / "chunks.json"
        meta_path = self.vectorstore_dir / "index_meta.json"

        has_built_index = (
            faiss_path.is_file() and bm25_path.is_file() and chunks_path.is_file()
        )

        if has_built_index:
            with chunks_path.open("r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            with bm25_path.open("rb") as f:
                bm25_payload = pickle.load(f)
            self.bm25_index = bm25_payload["bm25"]

            if meta_path.is_file():
                with meta_path.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.embedding_model_name = meta.get(
                    "embedding_model", self.embedding_model_name
                )

            try:
                import faiss
                from sentence_transformers import SentenceTransformer

                self.faiss_index = faiss.read_index(str(faiss_path))
                self.embedder = SentenceTransformer(self.embedding_model_name)
                self.retriever_mode = "hybrid_rrf"
                logger.info(
                    "Hybrid Retriever (FAISS + BM25 RRF) siap (%d chunk).",
                    len(self.chunks),
                )
                return
            except Exception as exc:
                # Jika di lokal belum bisa mengunduh model embedding, tetap jalankan BM25 dari chunks.json
                self.faiss_index = None
                self.embedder = None
                self.retriever_mode = "bm25_chunks"
                logger.warning(
                    "FAISS/Embedder tidak dapat dimuat (%s). "
                    "Retriever beralih ke BM25 atas chunks.json.",
                    exc,
                )
                return

        # Fallback jika vectorstore/ masih kosong: bangun indeks BM25 in-memory dari data/raw/
        self._init_in_memory_demo_retriever()

    def _init_in_memory_demo_retriever(self) -> None:
        """Membangun retriever BM25 in-memory dari data/raw untuk pengujian Mock Mode."""
        if not self.raw_dir.exists():
            self.chunks = []
            self.bm25_index = None
            self.retriever_mode = "empty"
            logger.warning("Direktori data/raw tidak ditemukan: %s", self.raw_dir)
            return

        documents = load_documents_from_dir(self.raw_dir)
        chunks: list[dict[str, Any]] = []
        chunk_id = 0
        for doc in documents:
            doc_chunks = chunk_text(
                doc["text"], chunk_size=self.chunk_size, overlap=self.chunk_overlap
            )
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

        self.chunks = chunks
        tokenized_corpus = [tokenize_for_bm25(c["normalized_text"]) for c in chunks]
        if not tokenized_corpus:
            self.bm25_index = None
            self.retriever_mode = "empty"
            return

        try:
            from rank_bm25 import BM25Okapi

            self.bm25_index = BM25Okapi(tokenized_corpus)
        except ImportError:
            self.bm25_index = _SimpleBM25(tokenized_corpus)

        self.retriever_mode = "in_memory_demo"
        logger.info(
            "In-memory BM25 Demo Retriever aktif (%d chunk dari data/raw).",
            len(self.chunks),
        )

    def get_status(self) -> dict[str, Any]:
        """Mengembalikan ringkasan status engine untuk ditampilkan di UI atau logging."""
        return {
            "mode": "mock" if self.is_mock_mode else "active",
            "is_mock_mode": self.is_mock_mode,
            "model_loaded": not self.is_mock_mode,
            "device": self.device,
            "retriever_mode": self.retriever_mode,
            "num_chunks": len(self.chunks),
            "status_reason": self.model_status_reason,
        }

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Mengambil top-k potongan dokumen paling relevan menggunakan Hybrid RRF."""
        if not query or not query.strip() or not self.chunks or top_k <= 0:
            return []

        cleaned_query = clean_text(query)
        expanded_query = normalize_uinsa_terms(cleaned_query, mode="expand")
        candidate_k = min(len(self.chunks), max(top_k * 4, 12))

        faiss_ranks: dict[int, int] = {}
        faiss_scores: dict[int, float] = {}
        bm25_ranks: dict[int, int] = {}
        bm25_scores: dict[int, float] = {}

        # 1. Dense retrieval (FAISS dengan prefix 'query: ' untuk E5)
        if self.faiss_index is not None and self.embedder is not None:
            import numpy as np

            q_vec = self.embedder.encode(
                [f"query: {expanded_query}"],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            q_vec = np.asarray(q_vec, dtype=np.float32)
            scores, indices = self.faiss_index.search(q_vec, candidate_k)
            for rank_pos, (idx, score) in enumerate(
                zip(indices[0], scores[0]), start=1
            ):
                if int(idx) >= 0:
                    faiss_ranks[int(idx)] = rank_pos
                    faiss_scores[int(idx)] = float(score)

        # 2. Lexical retrieval (BM25)
        if self.bm25_index is not None:
            q_tokens = tokenize_for_bm25(cleaned_query)
            if q_tokens:
                raw_scores = self.bm25_index.get_scores(q_tokens)
                ranked_bm25 = sorted(
                    enumerate(raw_scores), key=lambda item: float(item[1]), reverse=True
                )
                positive_ranked = [
                    (idx, float(score))
                    for idx, score in ranked_bm25[:candidate_k]
                    if float(score) > 0.0
                ]
                for rank_pos, (idx, score) in enumerate(positive_ranked, start=1):
                    bm25_ranks[idx] = rank_pos
                    bm25_scores[idx] = score

        # 3. Reciprocal Rank Fusion (RRF)
        candidate_ids = set(faiss_ranks.keys()) | set(bm25_ranks.keys())
        if not candidate_ids:
            return []

        fused: list[tuple[int, float]] = []
        for idx in candidate_ids:
            rrf_score = 0.0
            if idx in faiss_ranks:
                rrf_score += 1.0 / (self.rrf_k + faiss_ranks[idx])
            if idx in bm25_ranks:
                rrf_score += 1.0 / (self.rrf_k + bm25_ranks[idx])
            fused.append((idx, rrf_score))

        fused.sort(
            key=lambda item: (
                item[1],
                bm25_scores.get(item[0], 0.0),
                faiss_scores.get(item[0], 0.0),
            ),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for idx, rrf_score in fused[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.get("chunk_id", idx),
                    "source": chunk["source"],
                    "chunk_index": chunk.get("chunk_index", 0),
                    "text": chunk["text"],
                    "rrf_score": round(rrf_score, 6),
                    "faiss_rank": faiss_ranks.get(idx),
                    "bm25_rank": bm25_ranks.get(idx),
                    "faiss_score": round(faiss_scores[idx], 4)
                    if idx in faiss_scores
                    else None,
                    "bm25_score": round(bm25_scores[idx], 4)
                    if idx in bm25_scores
                    else None,
                }
            )
        return results

    def generate_from_context(
        self,
        question: str,
        context_text: str,
        max_new_tokens: int = 224,
        max_input_length: int = 768,
    ) -> str:
        """Menghasilkan jawaban secara deterministik (do_sample=False) dari konteks gabungan."""
        if not context_text or not context_text.strip():
            return NO_INFO_RESPONSE

        if self.is_mock_mode or self.model is None or self.tokenizer is None:
            return self._generate_mock_answer(
                question=question,
                contexts=[{"source": "referensi", "text": context_text, "bm25_score": None}],
            )

        prompt = format_indot5_prompt(question=question, context=context_text)
        inputs = self.tokenizer(
            prompt,
            max_length=max_input_length,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self._torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=4,
                no_repeat_ngram_size=3,
                repetition_penalty=1.15,
                early_stopping=True,
            )

        raw_answer = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return _clean_generated_answer(raw_answer)

    def _generate_mock_answer(
        self,
        question: str,
        contexts: list[dict[str, Any]],
    ) -> str:
        """Menghasilkan jawaban ekstraktif simulasi saat bobot model Colab belum tersedia."""
        if not contexts:
            return NO_INFO_RESPONSE

        query_tokens = set(tokenize_for_bm25(question))
        raw_query_tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", question.lower())) & query_tokens
        if not query_tokens:
            return NO_INFO_RESPONSE

        idf_map: dict[str, float] = getattr(self.bm25_index, "idf", {}) or {}
        scored_sentences: list[tuple[float, int, int, str]] = []
        abbr_dot_re = re.compile(r"\b(Jl|Dr|Ir|Prof|No|Gn|Kec|Kel|K\.H|H|A|\d{1,2})\.")

        for ctx_rank, ctx in enumerate(contexts):
            # Lindungi titik pada singkatan alamat/gelar/nomor agar kalimat tidak terpotong di tengah
            masked_text = abbr_dot_re.sub(r"\1<DOT>", ctx["text"])
            raw_sentences = [
                s.replace("<DOT>", ".")
                for s in re.split(r"(?<=[.!?])\s+|\n+", masked_text)
            ]
            for sent_idx, sent in enumerate(raw_sentences):
                sent_clean = sent.strip(" -\t")
                if len(sent_clean) < 12:
                    continue
                sent_tokens = set(tokenize_for_bm25(sent_clean))
                matched_tokens = query_tokens & sent_tokens
                if not matched_tokens:
                    continue

                # Skor berbasis IDF agar istilah spesifik (mis. FST, FEBI, SIAKAD) mendominasi
                idf_score = sum(idf_map.get(tok, 1.0) for tok in matched_tokens)
                raw_bonus = 0.4 * len(raw_query_tokens & sent_tokens)
                rank_bonus = 0.25 / (ctx_rank + 1)
                score = idf_score + raw_bonus + rank_bonus
                scored_sentences.append((score, ctx_rank, sent_idx, sent_clean))

        if not scored_sentences:
            return NO_INFO_RESPONSE

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        best_ctx_rank = scored_sentences[0][1]
        # Utamakan kalimat relevan dari chunk teratas yang sama agar konteks tetap koheren
        same_chunk_top = [s for s in scored_sentences if s[1] == best_ctx_rank][:2]
        selected = sorted(same_chunk_top, key=lambda item: item[2])
        summary = " ".join(item[3] for item in selected)
        return (
            f"{summary}\n\n"
            "_(Catatan: Jawaban simulasi dari **Mock Mode** berbasis ekstraksi konteks teratas "
            "karena model fine-tuned IndoT5 belum dimuat.)_"
        )

    def ask(
        self,
        question: str,
        top_k: int = 3,
        chat_history: list[dict[str, Any]] | None = None,
        min_faiss_only_score: float = 0.83,
    ) -> dict[str, Any]:
        """Pipeline lengkap RAG: sapaan natural, follow-up retrieval, Hybrid RRF, dan IndoT5."""
        cleaned_question = clean_text(question)
        if not cleaned_question:
            return {
                "answer": "Silakan masukkan pertanyaan seputar UINSA Surabaya.",
                "sources": [],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }

        chitchat_reply = _handle_chitchat(cleaned_question)
        if chitchat_reply is not None:
            return {
                "answer": chitchat_reply,
                "sources": [],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }

        retrieval_query = _enrich_followup_query(cleaned_question, chat_history)
        sources = self.retrieve(retrieval_query, top_k=top_k)
        if not sources:
            return {
                "answer": NO_INFO_RESPONSE,
                "sources": [],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }

        # Guard anti-halusinasi: jika tidak ada kecocokan leksikal BM25 sama sekali
        # dan skor semantik FAISS sangat rendah, hentikan sebelum memanggil model generatif.
        has_bm25_hit = any(src.get("bm25_score") is not None for src in sources)
        max_faiss = max(
            (src["faiss_score"] for src in sources if src.get("faiss_score") is not None),
            default=None,
        )
        if not has_bm25_hit and max_faiss is not None and max_faiss < min_faiss_only_score:
            return {
                "answer": NO_INFO_RESPONSE,
                "sources": [],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }

        if self.is_mock_mode:
            answer = self._generate_mock_answer(retrieval_query, sources)
        else:
            combined_context = "\n\n".join(src["text"] for src in sources)
            answer = self.generate_from_context(
                question=retrieval_query,
                context_text=combined_context,
            )

        return {
            "answer": answer,
            "sources": sources,
            "is_mock_mode": self.is_mock_mode,
            "retriever_mode": self.retriever_mode,
        }
