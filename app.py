"""Antarmuka Chatbot Streamlit UinsaGPT bergaya Glassmorphism Hijau (Hybrid RAG + IndoT5-base V12)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

# Pastikan root proyek uinsagpt berada di sys.path agar modul src dapat diimpor.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_engine import UinsaGPTEngine

st.set_page_config(
    page_title="UinsaGPT — Asisten informasi UINSA Surabaya",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

SUGGESTIONS: dict[str, str] = {
    ":material/groups: Pimpinan UINSA": "Siapa Rektor dan Wakil Rektor UINSA periode 2026-2030?",
    ":material/science: Prodi FST Saintek": "Apa saja prodi S1 dan S2 terbaru di FST UINSA?",
    ":material/workspace_premium: Gelar & Akreditasi": "Apa gelar lulusan dan status akreditasi prodi di FST UINSA?",
    ":material/payments: UKT & Tarisa": "Bagaimana cara bayar UKT lewat Tarisa dan apakah ada IPI/SPI?",
}

GLASS_THEME_CSS = """
<style>
/* Latar belakang gelap obsidian dengan pendar aurora hijau zamrud khas UINSA (referensi Opera Neon) */
.stApp {
    background:
        radial-gradient(ellipse 46% 38% at 54% 46%, rgba(16, 185, 129, 0.24) 0%, rgba(5, 150, 105, 0.11) 42%, transparent 74%),
        radial-gradient(circle 340px at 42% 58%, rgba(52, 211, 153, 0.14) 0%, transparent 70%),
        radial-gradient(circle 420px at 66% 32%, rgba(6, 78, 59, 0.30) 0%, transparent 72%),
        #030A07;
    background-attachment: fixed;
}

.stApp > header {
    background: transparent !important;
}

/* Sidebar kaca hijau gelap transparan */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(4, 18, 12, 0.78) 0%, rgba(3, 12, 8, 0.86) 100%) !important;
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    border-right: 1px solid rgba(52, 211, 153, 0.16);
}

/* Kartu status glassmorphism di sidebar */
.st-key-sidebar_status_card,
.st-key-sidebar_retriever_card {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.10) 0%, rgba(6, 44, 30, 0.45) 100%);
    backdrop-filter: blur(18px) saturate(145%);
    -webkit-backdrop-filter: blur(18px) saturate(145%);
    border: 1px solid rgba(52, 211, 153, 0.22);
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
    box-shadow: inset 0 1px 0 rgba(167, 243, 208, 0.10), 0 8px 24px rgba(0, 0, 0, 0.28);
}

.st-key-reset_chat_btn button {
    background: rgba(16, 185, 129, 0.10) !important;
    border: 1px solid rgba(52, 211, 153, 0.28) !important;
    color: #D1FAE5 !important;
    backdrop-filter: blur(12px);
    transition: all 0.2s ease;
}

.st-key-reset_chat_btn button:hover {
    background: rgba(16, 185, 129, 0.22) !important;
    border-color: rgba(110, 231, 183, 0.55) !important;
    box-shadow: 0 0 18px rgba(16, 185, 129, 0.24);
}

/* Top bar tipis ala Opera Neon */
.neon-topbar {
    text-align: center;
    letter-spacing: 0.24em;
    font-size: 0.74rem;
    font-weight: 600;
    color: rgba(167, 243, 208, 0.78);
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

/* Hero tengah saat chat kosong */
.st-key-neon_hero_shell {
    max-width: 760px;
    margin: 7.5vh auto 0 auto;
    padding: 2.2rem 2rem 1.8rem 2rem;
    border-radius: 24px;
    background: linear-gradient(145deg, rgba(12, 34, 24, 0.42) 0%, rgba(4, 15, 10, 0.56) 100%);
    backdrop-filter: blur(26px) saturate(165%);
    -webkit-backdrop-filter: blur(26px) saturate(165%);
    border: 1px solid rgba(52, 211, 153, 0.22);
    box-shadow:
        0 24px 64px rgba(0, 0, 0, 0.55),
        0 0 80px rgba(16, 185, 129, 0.16),
        inset 0 1px 0 rgba(167, 243, 208, 0.14);
}

.neon-hero-title {
    text-align: center;
    font-size: clamp(1.65rem, 3vw, 2.25rem);
    font-weight: 500;
    letter-spacing: -0.02em;
    color: #F0FDF4;
    margin: 0.25rem 0 0.4rem 0;
}

.neon-hero-sub {
    text-align: center;
    font-size: 0.92rem;
    color: rgba(167, 243, 208, 0.78);
    margin-bottom: 1.35rem;
}

/* Input chat bergaya frosted emerald glass pill dengan tombol kirim hijau menyala */
.st-key-hero_chat_input [data-testid="stChatInput"],
.st-key-bottom_chat_input [data-testid="stChatInput"] {
    background: rgba(8, 24, 17, 0.68) !important;
    backdrop-filter: blur(22px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(160%) !important;
    border: 1px solid rgba(52, 211, 153, 0.32) !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 32px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(167, 243, 208, 0.12) !important;
}

.st-key-hero_chat_input [data-testid="stChatInput"]:focus-within,
.st-key-bottom_chat_input [data-testid="stChatInput"]:focus-within {
    border-color: rgba(52, 211, 153, 0.72) !important;
    box-shadow: 0 0 26px rgba(16, 185, 129, 0.28), inset 0 1px 0 rgba(167, 243, 208, 0.20) !important;
}

.st-key-hero_chat_input [data-testid="stChatInputSubmitButton"],
.st-key-bottom_chat_input [data-testid="stChatInputSubmitButton"] {
    background: linear-gradient(135deg, #10B981 0%, #059669 100%) !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
    box-shadow: 0 4px 14px rgba(16, 185, 129, 0.42);
}

/* Kartu gelembung chat glassmorphism untuk percakapan aktif */
[class*="st-key-chat_bubble_assistant_"] {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.09) 0%, rgba(7, 24, 17, 0.66) 100%);
    backdrop-filter: blur(18px) saturate(145%);
    -webkit-backdrop-filter: blur(18px) saturate(145%);
    border: 1px solid rgba(52, 211, 153, 0.20);
    border-radius: 16px;
    padding: 0.9rem 1.1rem 0.65rem 1.1rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(167, 243, 208, 0.08);
}

[class*="st-key-chat_bubble_user_"] {
    background: rgba(16, 185, 129, 0.14);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(52, 211, 153, 0.30);
    border-radius: 16px;
    padding: 0.75rem 1.05rem;
}

.st-key-hero_suggestions_box {
    margin-top: 0.95rem;
}
</style>
"""


@st.cache_resource(show_spinner="Memuat UinsaGPT Engine & indeks referensi...")
def load_uinsagpt_engine(force_mock: bool = False) -> UinsaGPTEngine:
    """Memuat model IndoT5 dan indeks FAISS/BM25 sekali saja menggunakan cache_resource."""
    return UinsaGPTEngine(force_mock=force_mock)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.pop("hero_suggestions", None)


def _render_sources_expander(sources: list[dict[str, Any]], msg_id: str) -> None:
    """Menampilkan sumber referensi dokumen dan potongan konteks di bawah jawaban bot."""
    with st.expander("Sumber referensi dokumen", icon=":material/menu_book:", key=f"src_exp_{msg_id}"):
        if not sources:
            st.caption("Tidak ditemukan potongan dokumen referensi yang relevan.")
            return

        for idx, src in enumerate(sources, start=1):
            score_parts = [f"RRF `{src.get('rrf_score', 0.0):.4f}`"]
            if src.get("faiss_score") is not None:
                score_parts.append(f"FAISS `{src['faiss_score']:.4f}`")
            if src.get("bm25_score") is not None:
                score_parts.append(f"BM25 `{src['bm25_score']:.2f}`")

            st.markdown(
                f"**{idx}. `{src['source']}`** "
                f"(Chunk #{src.get('chunk_index', 0)} · {' · '.join(score_parts)})"
            )
            st.caption(src["text"])


def _render_chat_message(msg: dict[str, Any], idx: int) -> None:
    """Merender satu pesan percakapan dalam wadah glassmorphism hijau."""
    msg_id = msg.get("id") or f"idx_{idx}"
    role = msg["role"]
    avatar = ":material/person:" if role == "user" else ":material/auto_awesome:"
    bubble_key = f"chat_bubble_user_{msg_id}" if role == "user" else f"chat_bubble_assistant_{msg_id}"

    with st.chat_message(role, avatar=avatar):
        with st.container(key=bubble_key):
            st.markdown(msg["content"])
            if role == "assistant":
                _render_sources_expander(msg.get("sources", []), msg_id=msg_id)


def main() -> None:
    _init_session_state()
    st.html(GLASS_THEME_CSS)

    # Sidebar Kontrol & Status Model bergaya glassmorphism hijau
    with st.sidebar:
        st.markdown("### :material/school: UinsaGPT")
        st.caption(
            "Asisten informasi akademik & kampus UIN Sunan Ampel Surabaya"
        )

        st.space("small")
        mode_choice = st.segmented_control(
            "Mode inferensi",
            options=["Fine-tuned V12", "Mock ekstraktif"],
            default="Fine-tuned V12",
            selection_mode="single",
            required=True,
            width="stretch",
            key="mode_choice_control",
            help="Pilih Mock ekstraktif bila ingin simulasi jawaban tanpa memuat bobot IndoT5.",
        )
        force_mock = (mode_choice == "Mock ekstraktif")

        engine = load_uinsagpt_engine(force_mock=force_mock)
        status = engine.get_status()

        with st.container(key="sidebar_status_card"):
            st.caption("Status model")
            if status["is_mock_mode"]:
                st.badge("Mock mode (lokal)", icon=":material/science:", color="orange")
                st.caption(status["status_reason"])
            else:
                st.badge(
                    f"Active Model V12 ({status['device'].upper()})",
                    icon=":material/verified:",
                    color="green",
                )
                st.caption("Basis data resmi uinsa.ac.id & lecturer.uinsa.ac.id · 12 dokumen.")

        retriever_labels = {
            "hybrid_rrf": "Hybrid FAISS + BM25 RRF",
            "bm25_chunks": "BM25 lexical (chunks.json)",
            "in_memory_demo": "BM25 demo (data/raw)",
            "empty": "Belum ada indeks",
        }
        with st.container(key="sidebar_retriever_card"):
            st.caption("Mesin pencari referensi")
            st.markdown(
                f"**{retriever_labels.get(status['retriever_mode'], status['retriever_mode'])}**\n\n"
                f"Total chunk aktif: `{status['num_chunks']}`"
            )

        st.space("small")
        top_k = st.slider(
            "Jumlah dokumen (top_k)",
            min_value=1,
            max_value=6,
            value=2,
            step=1,
            key="top_k_slider",
            help="Disarankan 1-2 agar konteks selaras dengan pelatihan IndoT5 V12 (maks 768 token).",
        )

        st.button(
            "Reset percakapan",
            icon=":material/refresh:",
            type="secondary",
            width="stretch",
            key="reset_chat_btn",
            on_click=_reset_chat,
        )

    # Header atas minimalis ala Opera Neon
    st.html('<div class="neon-topbar">UINSAGPT · HYBRID RAG + INDOT5 V12</div>')

    prompt: str | None = None
    hero_slot = st.empty()

    if not st.session_state.messages:
        # Layar awal terpusat ala Opera Neon dengan kartu kaca hijau menyala
        with hero_slot.container(key="neon_hero_shell"):
            st.html(
                '<div class="neon-hero-title">Ada yang bisa saya bantu seputar UINSA?</div>'
                '<div class="neon-hero-sub">Tanyakan pimpinan, fakultas, prodi, gelar lulusan, akreditasi, UKT/PMB, hingga direktori dosen resmi.</div>'
            )
            typed_hero = st.chat_input(
                "Tanyakan sesuatu tentang UINSA Surabaya...",
                key="hero_chat_input",
                submit_mode="disable",
            )
            with st.container(key="hero_suggestions_box"):
                selected_pill = st.pills(
                    "Contoh pertanyaan cepat",
                    options=list(SUGGESTIONS.keys()),
                    label_visibility="collapsed",
                    key="hero_suggestions",
                )
            if typed_hero:
                prompt = str(typed_hero)
            elif selected_pill:
                prompt = SUGGESTIONS[selected_pill]
    else:
        # Mode percakapan aktif: tampilkan riwayat + chat_input mengambang di bawah
        for idx, msg in enumerate(st.session_state.messages):
            _render_chat_message(msg, idx)

        typed_bottom = st.chat_input(
            "Tulis pertanyaan lanjutan tentang UINSA Surabaya...",
            key="bottom_chat_input",
            submit_mode="disable",
        )
        if typed_bottom:
            prompt = str(typed_bottom)

    if prompt:
        if hero_slot is not None:
            hero_slot.empty()

        user_msg_id = uuid.uuid4().hex[:10]
        st.session_state.messages.append(
            {"id": user_msg_id, "role": "user", "content": prompt}
        )
        _render_chat_message(st.session_state.messages[-1], len(st.session_state.messages) - 1)

        bot_msg_id = uuid.uuid4().hex[:10]
        with st.chat_message("assistant", avatar=":material/auto_awesome:"):
            with st.spinner("Menelusuri dokumen resmi UINSA dan menyusun jawaban..."):
                result = engine.ask(
                    question=prompt,
                    top_k=top_k,
                    chat_history=st.session_state.messages[:-1],
                )
            with st.container(key=f"chat_bubble_assistant_{bot_msg_id}"):
                st.markdown(result["answer"])
                _render_sources_expander(result["sources"], msg_id=bot_msg_id)

        st.session_state.messages.append(
            {
                "id": bot_msg_id,
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
