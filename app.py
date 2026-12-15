"""Antarmuka Chatbot Streamlit UINsaGPT bergaya Minimalist Retro Pixel Art (Hybrid RAG + IndoT5-base V14)."""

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

from src.pixel_theme import (
    PIXEL_THEME_CSS,
    build_animated_background,
    pixel_mascot_html,
    pixel_sidebar_grass_html,
    pixel_sparkle_left_html,
    pixel_sparkle_right_html,
)
from src.rag_engine import UinsaGPTEngine

st.set_page_config(
    page_title="UINsaGPT — Asisten Informasi UINSA Surabaya",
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


def _get_secret(key: str) -> str | None:
    """Membaca konfigurasi opsional dari Streamlit Secrets tanpa gagal saat secrets.toml belum ada."""
    try:
        val = st.secrets.get(key)
        return str(val).strip() if val else None
    except Exception:
        return None


def _get_engine_cache_sig() -> str:
    """Signature file indeks, model, & konfigurasi remote agar cache_resource otomatis segar saat diperbarui."""
    parts: list[str] = []
    for rel in ("vectorstore/index_meta.json", "models/uinsagpt_model/config.json"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            st_stat = p.stat()
            parts.append(f"{rel}:{st_stat.st_mtime_ns}:{st_stat.st_size}")
    for skey in ("UINSAGPT_MODEL_REPO", "UINSAGPT_MODEL_URL", "UINSAGPT_LOW_MEM", "UINSAGPT_SKIP_FAISS"):
        sval = _get_secret(skey)
        if sval:
            parts.append(f"{skey}:{sval}")
    return "|".join(parts)


@st.cache_resource(max_entries=1, show_spinner="Memuat UinsaGPT Engine & bobot IndoT5 V14...")
def load_uinsagpt_engine(
    force_mock: bool = False,
    cache_sig: str = "",
    model_repo_id: str | None = None,
    model_url: str | None = None,
    low_mem: bool | None = None,
    skip_faiss: bool | None = None,
) -> UinsaGPTEngine:
    """Memuat model IndoT5 dan indeks FAISS/BM25 sekali saja menggunakan cache_resource."""
    _ = cache_sig
    return UinsaGPTEngine(
        force_mock=force_mock,
        model_repo_id=model_repo_id,
        model_url=model_url,
        low_mem=low_mem,
        skip_faiss=skip_faiss,
    )


def _init_session_state() -> None:
    chats: dict[str, list[dict[str, Any]]] = st.session_state.setdefault("chats", {})
    if "chat_id" not in st.session_state or st.session_state["chat_id"] not in chats:
        new_id = uuid.uuid4().hex[:10]
        st.session_state["chat_id"] = new_id
        chats[new_id] = []


def _new_chat() -> None:
    chats: dict[str, list[dict[str, Any]]] = st.session_state["chats"]
    open_id: str = st.session_state["chat_id"]
    if chats.get(open_id):
        new_id = uuid.uuid4().hex[:10]
        chats[new_id] = []
        st.session_state["chat_id"] = new_id
    st.session_state.pop("hero_suggestions", None)


def _open_chat(chat_id: str) -> None:
    if chat_id in st.session_state["chats"]:
        st.session_state["chat_id"] = chat_id
    st.session_state.pop("hero_suggestions", None)


def _chat_title(messages: list[dict[str, Any]]) -> str:
    first = next((m["content"] for m in messages if m.get("role") == "user"), "Percakapan baru")
    cleaned = " ".join(first.split())
    return f"{cleaned[:42]}..." if len(cleaned) > 42 else cleaned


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
    """Merender satu pesan percakapan dalam wadah retro pixel-art."""
    msg_id = msg.get("id") or f"idx_{idx}"
    role = msg["role"]
    avatar = ":material/person:" if role == "user" else ":material/smart_toy:"
    bubble_key = f"chat_bubble_user_{msg_id}" if role == "user" else f"chat_bubble_assistant_{msg_id}"

    with st.chat_message(role, avatar=avatar):
        with st.container(key=bubble_key):
            st.markdown(msg["content"])
            if role == "assistant":
                _render_sources_expander(msg.get("sources", []), msg_id=msg_id)


def main() -> None:
    _init_session_state()
    chats: dict[str, list[dict[str, Any]]] = st.session_state["chats"]
    open_id: str = st.session_state["chat_id"]
    messages: list[dict[str, Any]] = chats.setdefault(open_id, [])

    st.html(PIXEL_THEME_CSS)
    st.html(build_animated_background())

    # Sidebar Kontrol, Riwayat Chat & Status Model bergaya retro pixel-art
    with st.sidebar:
        st.html(
            f'<div class="pixel-brand-row">{pixel_mascot_html()}'
            '<div class="pixel-brand-title">UIN<span>sa</span>GPT</div></div>'
        )
        st.caption(
            "Asisten Informasi Akademik & Kampus UIN Sunan Ampel Surabaya"
        )

        st.button(
            "Chat baru",
            icon=":material/edit_square:",
            type="secondary",
            width="stretch",
            key="new_chat_btn",
            on_click=_new_chat,
        )

        non_empty_chats = [(cid, c_msgs) for cid, c_msgs in reversed(list(chats.items())) if c_msgs]
        with st.container(key="sidebar_history_card"):
            st.caption("Riwayat chat")
            if not non_empty_chats:
                st.caption("Belum ada riwayat percakapan.")
            else:
                with st.container(gap=None):
                    for cid, c_msgs in non_empty_chats:
                        title = _chat_title(c_msgs)
                        is_active = cid == open_id
                        st.button(
                            f"**▸ {title}**" if is_active else title,
                            type="tertiary",
                            wrap=False,
                            width="stretch",
                            key=f"chat_hist_{cid}",
                            on_click=_open_chat,
                            args=(cid,),
                        )

        st.space("small")
        mode_choice = st.segmented_control(
            "Mode inferensi",
            options=["Fine-tuned V14", "Mock ekstraktif"],
            default="Fine-tuned V14",
            selection_mode="single",
            required=True,
            width="stretch",
            key="mode_choice_control",
            help="Pilih Mock ekstraktif bila ingin simulasi jawaban tanpa memuat bobot IndoT5.",
        )
        force_mock = (mode_choice == "Mock ekstraktif")

        low_mem_sec = _get_secret("UINSAGPT_LOW_MEM")
        skip_faiss_sec = _get_secret("UINSAGPT_SKIP_FAISS")
        engine = load_uinsagpt_engine(
            force_mock=force_mock,
            cache_sig=_get_engine_cache_sig(),
            model_repo_id=_get_secret("UINSAGPT_MODEL_REPO"),
            model_url=_get_secret("UINSAGPT_MODEL_URL"),
            low_mem=(low_mem_sec.lower() in ("1", "true")) if low_mem_sec is not None else None,
            skip_faiss=(skip_faiss_sec.lower() in ("1", "true")) if skip_faiss_sec is not None else None,
        )
        status = engine.get_status()

        with st.container(key="sidebar_status_card"):
            st.caption("Status model")
            if status["is_mock_mode"]:
                st.badge("Mock mode (lokal)", icon=":material/science:", color="orange")
                st.caption(status["status_reason"])
            else:
                st.badge(
                    f"Active Model V14 ({status['device'].upper()})",
                    icon=":material/verified:",
                    color="green",
                )
                st.caption("Basis data resmi UINSA, Kemenag, & SNPMB · 17 dokumen.")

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
            help="Disarankan 1-2 agar konteks selaras dengan pelatihan IndoT5 V14 (maks 768 token).",
        )
        st.html(pixel_sidebar_grass_html())

    # Header atas minimalis retro pixel-art
    st.html(
        '<div class="pixel-topbar-wrap">'
        '<div class="pixel-topbar">'
        '<span class="accent-green">UINsaGPT</span> · Hybrid RAG + IndoT5 '
        '<span class="accent-cyan">V14</span>'
        "</div></div>"
    )

    prompt: str | None = None
    hero_slot = st.empty()
    was_empty = not messages

    if was_empty:
        # Layar awal terpusat bergaya arkade 8-bit dengan Twin Towers di latar bawah
        with hero_slot.container(key="pixel_hero_shell"):
            st.html(
                '<div class="pixel-welcome-card">'
                f"{pixel_sparkle_left_html()}"
                f"{pixel_sparkle_right_html()}"
                '<div class="pixel-welcome-title">Ada yang bisa saya bantu<br>seputar <span class="accent-uinsa">UINSA</span>?</div>'
                '<div class="pixel-welcome-sub">Tanyakan pimpinan, fakultas, prodi, gelar lulusan, akreditasi, UKT/PMB, hingga direktori dosen resmi.</div>'
                "</div>"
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
        for idx, msg in enumerate(messages):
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
        if was_empty:
            # Tampilkan input nonaktif (tombol enter abu-abu) saat jawaban pertama sedang diproses
            st.chat_input(
                "Menunggu jawaban UINsaGPT...",
                key="pending_chat_input",
                disabled=True,
            )

        # Pindahkan percakapan aktif ke urutan teratas daftar riwayat sidebar
        chats[open_id] = chats.pop(open_id)

        user_msg_id = uuid.uuid4().hex[:10]
        messages.append({"id": user_msg_id, "role": "user", "content": prompt})
        _render_chat_message(messages[-1], len(messages) - 1)

        bot_msg_id = uuid.uuid4().hex[:10]
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            with st.spinner("Menelusuri dokumen resmi UINSA dan menyusun jawaban..."):
                result = engine.ask(
                    question=prompt,
                    top_k=top_k,
                    chat_history=messages[:-1],
                )
            with st.container(key=f"chat_bubble_assistant_{bot_msg_id}"):
                st.markdown(result["answer"])
                _render_sources_expander(result["sources"], msg_id=bot_msg_id)

        messages.append(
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
