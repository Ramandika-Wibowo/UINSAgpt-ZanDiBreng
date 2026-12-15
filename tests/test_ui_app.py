"""Headless AppTest UI verification for app.py (Neon-style green glassmorphism UI)."""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from streamlit.testing.v1 import AppTest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run(timeout=120)
    assert not at.exception, f"Initial load exception: {at.exception}"

    # 1. Switch to Mock ekstraktif in sidebar to verify fast interactive chat & hero->chat transition
    seg = [el for el in at.get("pills") + at.get("button_group") if getattr(el, "key", "") == "mode_choice_control"]
    assert seg, "Missing mode_choice_control segmented_control!"
    seg[0].select("Mock ekstraktif").run(timeout=30)
    assert not at.exception, f"Mock switch exception: {at.exception}"

    # 2. Submit a question via hero_chat_input and verify transition + assistant reply + reset
    hero_inputs = [el for el in at.chat_input if el.key == "hero_chat_input"]
    assert hero_inputs, "Expected hero_chat_input on empty state!"
    hero_inputs[0].set_value("prodi fst").run(timeout=30)
    assert not at.exception, f"Hero submit exception: {at.exception}"

    msgs = at.get("chat_message")
    assert len(msgs) >= 2, f"Expected user + assistant chat_message after submit, got {len(msgs)}"
    bottom_inputs = [el for el in at.chat_input if el.key == "bottom_chat_input"]
    assert bottom_inputs, "Expected bottom_chat_input in active chat state!"

    # 3. Mulai Chat baru -> hero kembali tampil & percakapan lama tercatat di Riwayat chat sidebar
    new_btns = [b for b in at.sidebar.button if b.key == "new_chat_btn"]
    assert new_btns, "Expected new_chat_btn in sidebar!"
    new_btns[0].click().run(timeout=30)
    assert not at.exception, f"New chat exception: {at.exception}"
    assert [el for el in at.chat_input if el.key == "hero_chat_input"], "Chat baru did not restore hero_chat_input!"

    hist_btns = [b for b in at.sidebar.button if (b.key or "").startswith("chat_hist_")]
    assert len(hist_btns) == 1 and "prodi fst" in hist_btns[0].label.lower(), f"Expected 'prodi fst' in sidebar history, got: {[b.label for b in hist_btns]}"

    # 4. Klik riwayat lama -> percakapan lama terbuka kembali beserta pesannya
    hist_btns[0].click().run(timeout=30)
    assert not at.exception, f"Switch chat exception: {at.exception}"
    assert len(at.get("chat_message")) >= 2, "Switching back to previous chat did not restore its messages!"
    assert [el for el in at.chat_input if el.key == "bottom_chat_input"], "Restored chat missing bottom_chat_input!"

    st_warnings = [w for w in caught if "streamlit" in str(w.filename).lower() and "deprecated" in str(w.message).lower()]
    assert not st_warnings, f"Deprecated Streamlit warnings: {[str(w.message) for w in st_warnings]}"

print("ALL STREAMLIT APPTEST UI CHECKS PASSED (0 exceptions, 0 deprecation warnings)!")
