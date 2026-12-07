"""Antarmuka Chatbot Streamlit untuk UinsaGPT (Hybrid RAG + IndoT5-base)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

# Pastikan root proyek uinsagpt berada di sys.path agar modul src dapat diimpor.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_engine import UinsaGPTEngine

st.set_page_config(
    page_title="UinsaGPT — Asisten Informasi UINSA Surabaya",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Memuat UinsaGPT Engine & indeks referensi...")
def load_uinsagpt_engine(force_mock: bool = False) -> UinsaGPTEngine:
    """Memuat model IndoT5 dan indeks FAISS/BM25 sekali saja menggunakan cache_resource."""
    return UinsaGPTEngine(force_mock=force_mock)


def _render_sources_expander(sources: list[dict[str, Any]]) -> None:
    """Menampilkan sumber referensi dokumen dan potongan konteks di bawah jawaban bot."""
    with st.expander("Sumber Referensi Dokumen"):
        if not sources:
            st.info("Tidak ditemukan potongan dokumen referensi yang relevan.")
            return

        for idx, src in enumerate(sources, start=1):
            score_parts = [f"RRF: `{src.get('rrf_score', 0.0):.4f}`"]
            if src.get("faiss_score") is not None:
                score_parts.append(f"FAISS: `{src['faiss_score']:.4f}`")
            if src.get("bm25_score") is not None:
                score_parts.append(f"BM25: `{src['bm25_score']:.2f}`")

            st.markdown(
                f"**{idx}. `{src['source']}`** "
                f"(Chunk #{src.get('chunk_index', 0)} | {' | '.join(score_parts)})"
            )
            st.caption(src["text"])
            if idx < len(sources):
                st.divider()


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def main() -> None:
    _init_session_state()

    # Sidebar Kontrol & Status Model
    with st.sidebar:
        st.title("🎓 UinsaGPT")
        st.caption(
            "Chatbot Tanya-Jawab Informasi Universitas Islam Negeri Sunan Ampel (UINSA) Surabaya"
        )
        st.divider()

        st.subheader("Mode Inferensi")
        mode_choice = st.radio(
            "Pilih mode jawaban",
            options=["Otomatis (Fine-Tuned Model)", "Mock Mode (Simulasi Ekstraktif)"],
            index=0,
            help="Gunakan Mock Mode untuk simulasi UI sebelum model hasil re-training Colab siap.",
        )
        force_mock = mode_choice.startswith("Mock Mode")

        engine = load_uinsagpt_engine(force_mock=force_mock)
        status = engine.get_status()

        st.subheader("Status Model")
        if status["is_mock_mode"]:
            st.warning("**Mock Mode (Simulasi Lokal)**")
            st.caption(status["status_reason"])
        else:
            st.success(f"**Active Fine-Tuned Model v3** ({status['device'].upper()})")
            st.caption("Model `IndoT5-base` v3 (data tervalidasi Desember 2026) siap melakukan inferensi.")

        retriever_labels = {
            "hybrid_rrf": "Hybrid Search (FAISS + BM25 RRF)",
            "bm25_chunks": "BM25 Lexical (chunks.json)",
            "in_memory_demo": "In-Memory BM25 Demo (data/raw)",
            "empty": "Belum ada dokumen terindeks",
        }
        st.info(
            f"**Retriever:** {retriever_labels.get(status['retriever_mode'], status['retriever_mode'])}\n\n"
            f"**Total Chunk:** `{status['num_chunks']}`"
        )

        st.divider()
        st.subheader("Pengaturan Retrieval")
        top_k = st.slider(
            "Jumlah dokumen (top_k)",
            min_value=1,
            max_value=8,
            value=3,
            step=1,
            help="Disarankan 2–3 agar konteks tetap fokus pada topik dan tidak terpotong batas 768 token IndoT5.",
        )

        st.divider()
        if st.button("Reset Percakapan", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

    # Area Utama Chatbot
    st.header("Asisten Informasi Akademik & Kampus UINSA")
    st.markdown(
        "Ajukan pertanyaan mengenai profil kampus, fakultas, program studi, "
        "layanan akademik, atau jalur penerimaan mahasiswa baru UINSA Surabaya."
    )

    if not st.session_state.messages:
        st.markdown("**Contoh pertanyaan cepat:**")
        sample_questions = [
            "Siapa Rektor & Wakil Rektor UINSA periode 2026–2030?",
            "Apa saja prodi S1 dan S2 terbaru di FST UINSA?",
            "Bagaimana cara bayar UKT lewat Tarisa dan apakah ada IPI/SPI?",
        ]
        cols = st.columns(len(sample_questions))
        for col, sample_q in zip(cols, sample_questions):
            if col.button(sample_q, use_container_width=True):
                st.session_state.pending_prompt = sample_q
                st.rerun()

    # Tampilkan riwayat percakapan
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources_expander(msg.get("sources", []))

    # Tangkap input pengguna dari chat_input atau tombol contoh cepat
    user_input = st.chat_input("Tulis pertanyaan tentang UINSA Surabaya...")
    prompt = user_input or st.session_state.pending_prompt
    if st.session_state.pending_prompt is not None:
        st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Menelusuri dokumen UINSA dan menyusun jawaban..."):
                result = engine.ask(
                    question=prompt,
                    top_k=top_k,
                    chat_history=st.session_state.messages[:-1],
                )

            st.markdown(result["answer"])
            _render_sources_expander(result["sources"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            }
        )


if __name__ == "__main__":
    main()
