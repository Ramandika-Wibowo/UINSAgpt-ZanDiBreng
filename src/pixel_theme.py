"""Komponen visual Minimalist Retro Pixel Art & latar animasi UINSA Twin Towers untuk Streamlit.

Catatan teknis: `st.html()` Streamlit mensanitasi tag `<svg>` inline via DOMPurify.
Seluruh aset pixel-art dikodekan sebagai `data:image/svg+xml;base64,...` pada CSS
`background-image` dan elemen `<div>` murni agar 100% tampil stabil di browser.
"""

from __future__ import annotations

import base64


def _svg_data_uri(svg: str) -> str:
    """Mengonversi string SVG menjadi data URI base64 yang aman dari sanitasi DOMPurify."""
    encoded = base64.b64encode(svg.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


_MASCOT_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 18 18" shape-rendering="crispEdges">
  <rect x="8" y="1" width="2" height="2" fill="#00E5A0"/>
  <rect x="7" y="3" width="4" height="1" fill="#A9BED5"/>
  <rect x="4" y="4" width="10" height="8" fill="#E6F2FA"/>
  <rect x="3" y="5" width="1" height="6" fill="#B5D0E4"/>
  <rect x="14" y="5" width="1" height="6" fill="#B5D0E4"/>
  <rect x="2" y="6" width="1" height="4" fill="#00C8D7"/>
  <rect x="15" y="6" width="1" height="4" fill="#00C8D7"/>
  <rect x="5" y="6" width="8" height="4" fill="#041E40"/>
  <rect x="6" y="7" width="2" height="2" fill="#00E5A0"/>
  <rect x="10" y="7" width="2" height="2" fill="#00E5A0"/>
  <rect x="6" y="12" width="6" height="2" fill="#8FB0CE"/>
  <rect x="4" y="14" width="10" height="3" fill="#00C8D7"/>
  <rect x="6" y="15" width="6" height="1" fill="#041E40"/>
</svg>
"""

_SPARKLE_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 11 11" shape-rendering="crispEdges">
  <rect x="5" y="0" width="1" height="11" fill="#FDE047"/>
  <rect x="0" y="5" width="11" height="1" fill="#FDE047"/>
  <rect x="4" y="3" width="3" height="5" fill="#FEF08A"/>
  <rect x="3" y="4" width="5" height="3" fill="#FEF08A"/>
  <rect x="5" y="5" width="1" height="1" fill="#FFFFFF"/>
</svg>
"""

_CLOUD_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 13" shape-rendering="crispEdges">
  <rect x="10" y="1" width="7" height="2" fill="#9BD0FF"/>
  <rect x="7" y="3" width="13" height="2" fill="#82BDF8"/>
  <rect x="4" y="5" width="19" height="3" fill="#63A2EA"/>
  <rect x="2" y="7" width="24" height="3" fill="#4B86CE"/>
  <rect x="1" y="9" width="26" height="2" fill="#3A6FB3"/>
  <rect x="3" y="11" width="22" height="1" fill="#27528C"/>
</svg>
"""

_SIDEBAR_GRASS_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 12" preserveAspectRatio="none" shape-rendering="crispEdges">
  <rect x="4" y="2" width="4" height="4" fill="#22C55E"/>
  <rect x="10" y="4" width="4" height="2" fill="#4ADE80"/>
  <rect x="106" y="3" width="4" height="3" fill="#4ADE80"/>
  <rect x="112" y="1" width="4" height="5" fill="#22C55E"/>
  <rect x="0" y="6" width="120" height="2" fill="#22C55E"/>
  <rect x="0" y="8" width="120" height="2" fill="#16A34A"/>
  <rect x="0" y="10" width="120" height="2" fill="#0F5132"/>
</svg>
"""

_CAMPUS_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 168" preserveAspectRatio="xMidYMax slice" shape-rendering="crispEdges">
  <style>
    .wf1 { animation: wf 7.5s steps(2, end) 1.1s infinite; }
    .wf2 { animation: wf 9.4s steps(2, end) 3.4s infinite; }
    .wf3 { animation: wf 11.2s steps(2, end) 0.5s infinite; }
    @keyframes wf {
      0%, 88%, 100% { opacity: 1; }
      91%, 95% { opacity: 0.35; }
    }
    @media (prefers-reduced-motion: reduce) {
      .wf1, .wf2, .wf3 { animation: none; }
    }
  </style>

  <!-- Siluet kota malam di kejauhan -->
  <g fill="#062349">
    <rect x="0" y="110" width="38" height="46"/>
    <rect x="44" y="96" width="30" height="60"/>
    <rect x="80" y="116" width="42" height="40"/>
    <rect x="128" y="102" width="32" height="54"/>
    <rect x="166" y="118" width="38" height="38"/>
    <rect x="210" y="106" width="30" height="50"/>
    <rect x="400" y="108" width="34" height="48"/>
    <rect x="440" y="98" width="32" height="58"/>
    <rect x="478" y="114" width="42" height="42"/>
    <rect x="526" y="96" width="32" height="60"/>
    <rect x="564" y="112" width="36" height="44"/>
    <rect x="606" y="100" width="34" height="56"/>
  </g>
  <!-- Titik lampu kota sangat halus -->
  <g fill="#0E3B6E">
    <rect x="52" y="104" width="4" height="4"/>
    <rect x="62" y="112" width="4" height="4"/>
    <rect x="536" y="104" width="4" height="4"/>
    <rect x="546" y="116" width="4" height="4"/>
  </g>

  <!-- Sayap bangunan kampus kiri -->
  <g>
    <rect x="126" y="118" width="58" height="38" fill="#C9DFEE"/>
    <rect x="124" y="115" width="62" height="3" fill="#18A8B5"/>
    <rect x="132" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="142" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="152" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="162" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="172" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="132" y="136" width="6" height="6" fill="#0B3B66"/>
    <rect x="142" y="136" width="6" height="6" fill="#FDE047" class="wf3"/>
    <rect x="152" y="136" width="6" height="6" fill="#0B3B66"/>
    <rect x="162" y="136" width="6" height="6" fill="#0B3B66"/>
    <rect x="172" y="136" width="6" height="6" fill="#0B3B66"/>

    <rect x="194" y="124" width="48" height="32" fill="#B5D0E4"/>
    <rect x="192" y="121" width="52" height="3" fill="#18A8B5"/>
    <rect x="200" y="130" width="6" height="6" fill="#0B3B66"/>
    <rect x="210" y="130" width="6" height="6" fill="#0B3B66"/>
    <rect x="220" y="130" width="6" height="6" fill="#0B3B66"/>
    <rect x="230" y="130" width="6" height="6" fill="#0B3B66"/>
    <rect x="214" y="142" width="8" height="14" fill="#082E54"/>
  </g>

  <!-- Sayap bangunan kampus kanan (simetris) -->
  <g>
    <rect x="398" y="124" width="48" height="32" fill="#B5D0E4"/>
    <rect x="396" y="121" width="52" height="3" fill="#18A8B5"/>
    <rect x="404" y="130" width="6" height="6" fill="#0B3B66"/>
    <rect x="414" y="130" width="6" height="6" fill="#0B3B66"/>
    <rect x="424" y="130" width="6" height="6" fill="#0B3B66"/>
    <rect x="434" y="130" width="6" height="6" fill="#0B3B66"/>
    <rect x="418" y="142" width="8" height="14" fill="#082E54"/>

    <rect x="456" y="118" width="58" height="38" fill="#C9DFEE"/>
    <rect x="454" y="115" width="62" height="3" fill="#18A8B5"/>
    <rect x="462" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="472" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="482" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="492" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="502" y="124" width="6" height="6" fill="#0B3B66"/>
    <rect x="462" y="136" width="6" height="6" fill="#0B3B66"/>
    <rect x="472" y="136" width="6" height="6" fill="#0B3B66"/>
    <rect x="482" y="136" width="6" height="6" fill="#00E5A0" class="wf2"/>
    <rect x="492" y="136" width="6" height="6" fill="#0B3B66"/>
    <rect x="502" y="136" width="6" height="6" fill="#0B3B66"/>
  </g>

  <!-- UINSA INTEGRATED TWIN TOWERS — MENARA KIRI -->
  <g>
    <rect x="252" y="34" width="56" height="122" fill="#E6F2FA"/>
    <rect x="248" y="30" width="64" height="4" fill="#18A8B5"/>
    <rect x="252" y="34" width="4" height="122" fill="#B5D0E4"/>
    <rect x="304" y="34" width="4" height="122" fill="#95B4CC"/>
    <!-- Panel pirus -->
    <rect x="258" y="40" width="44" height="104" fill="#0E7C8C"/>
    <!-- Bingkai lengkung runcing khas Twin Towers -->
    <rect x="278" y="44" width="4" height="4" fill="#E6F2FA"/>
    <rect x="274" y="48" width="12" height="4" fill="#E6F2FA"/>
    <rect x="270" y="52" width="20" height="6" fill="#E6F2FA"/>
    <rect x="266" y="58" width="28" height="86" fill="#E6F2FA"/>
    <!-- Kaca lengkung runcing dalam -->
    <rect x="278" y="50" width="4" height="4" fill="#0A3A63"/>
    <rect x="274" y="54" width="12" height="6" fill="#0A3A63"/>
    <rect x="270" y="60" width="20" height="84" fill="#0A3A63"/>
    <!-- Kisi vertikal & lantai -->
    <rect x="279" y="54" width="2" height="90" fill="#18A8B5"/>
    <rect x="274" y="62" width="2" height="82" fill="#C9DFEE"/>
    <rect x="284" y="62" width="2" height="82" fill="#C9DFEE"/>
    <rect x="270" y="78" width="20" height="2" fill="#18A8B5"/>
    <rect x="270" y="96" width="20" height="2" fill="#18A8B5"/>
    <rect x="270" y="114" width="20" height="2" fill="#18A8B5"/>
    <rect x="270" y="132" width="20" height="2" fill="#18A8B5"/>
    <!-- Kerlip halus beberapa jendela -->
    <rect x="271" y="82" width="3" height="6" fill="#FDE047" class="wf1"/>
    <rect x="286" y="100" width="3" height="6" fill="#00E5A0" class="wf2"/>
  </g>

  <!-- Jembatan & podium penghubung bawah Twin Towers -->
  <g>
    <rect x="308" y="120" width="24" height="36" fill="#D4E6F4"/>
    <rect x="308" y="117" width="24" height="3" fill="#18A8B5"/>
    <rect x="312" y="126" width="16" height="12" fill="#0A3A63"/>
    <rect x="316" y="142" width="8" height="14" fill="#082E54"/>
  </g>

  <!-- UINSA INTEGRATED TWIN TOWERS — MENARA KANAN (SIMETRIS) -->
  <g>
    <rect x="332" y="34" width="56" height="122" fill="#E6F2FA"/>
    <rect x="328" y="30" width="64" height="4" fill="#18A8B5"/>
    <rect x="332" y="34" width="4" height="122" fill="#B5D0E4"/>
    <rect x="384" y="34" width="4" height="122" fill="#95B4CC"/>
    <rect x="338" y="40" width="44" height="104" fill="#0E7C8C"/>
    <rect x="358" y="44" width="4" height="4" fill="#E6F2FA"/>
    <rect x="354" y="48" width="12" height="4" fill="#E6F2FA"/>
    <rect x="350" y="52" width="20" height="6" fill="#E6F2FA"/>
    <rect x="346" y="58" width="28" height="86" fill="#E6F2FA"/>
    <rect x="358" y="50" width="4" height="4" fill="#0A3A63"/>
    <rect x="354" y="54" width="12" height="6" fill="#0A3A63"/>
    <rect x="350" y="60" width="20" height="84" fill="#0A3A63"/>
    <rect x="359" y="54" width="2" height="90" fill="#18A8B5"/>
    <rect x="354" y="62" width="2" height="82" fill="#C9DFEE"/>
    <rect x="364" y="62" width="2" height="82" fill="#C9DFEE"/>
    <rect x="350" y="78" width="20" height="2" fill="#18A8B5"/>
    <rect x="350" y="96" width="20" height="2" fill="#18A8B5"/>
    <rect x="350" y="114" width="20" height="2" fill="#18A8B5"/>
    <rect x="350" y="132" width="20" height="2" fill="#18A8B5"/>
    <rect x="366" y="82" width="3" height="6" fill="#00E5A0" class="wf3"/>
    <rect x="351" y="100" width="3" height="6" fill="#FDE047" class="wf1"/>
  </g>

  <!-- Pohon pixel-art kiri & kanan -->
  <g>
    <!-- Pohon besar kiri -->
    <rect x="46" y="134" width="10" height="22" fill="#6B3F1D"/>
    <rect x="36" y="100" width="30" height="10" fill="#4ADE80"/>
    <rect x="28" y="110" width="46" height="14" fill="#22C55E"/>
    <rect x="32" y="124" width="38" height="12" fill="#15803D"/>
    <!-- Semak kiri -->
    <rect x="82" y="142" width="24" height="14" fill="#16A34A"/>
    <rect x="86" y="138" width="16" height="6" fill="#22C55E"/>

    <!-- Semak kanan -->
    <rect x="534" y="142" width="24" height="14" fill="#16A34A"/>
    <rect x="538" y="138" width="16" height="6" fill="#22C55E"/>
    <!-- Pohon besar kanan -->
    <rect x="584" y="134" width="10" height="22" fill="#6B3F1D"/>
    <rect x="574" y="100" width="30" height="10" fill="#4ADE80"/>
    <rect x="566" y="110" width="46" height="14" fill="#22C55E"/>
    <rect x="570" y="124" width="38" height="12" fill="#15803D"/>
  </g>

  <!-- Lapisan rumput pixel-art dasar -->
  <rect x="0" y="156" width="640" height="4" fill="#4ADE80"/>
  <rect x="0" y="160" width="640" height="4" fill="#22C55E"/>
  <rect x="0" y="164" width="640" height="4" fill="#15803D"/>
</svg>
"""

_STARS_SPEC = [
    # (idx, top%, left%, color, dur, delay, is_plus)
    (1, 9, 22, "#F2F7FF", 3.6, 0.2, False),
    (2, 13, 34, "#00E5A0", 4.8, 1.4, True),
    (3, 11, 56, "#F2F7FF", 4.1, 2.7, False),
    (4, 10, 78, "#00C8D7", 5.2, 0.9, True),
    (5, 16, 90, "#F2F7FF", 3.8, 3.1, False),
    (6, 22, 27, "#FDE047", 4.5, 1.9, True),
    (7, 25, 49, "#F2F7FF", 5.5, 0.4, False),
    (8, 20, 71, "#00E5A0", 3.9, 2.2, False),
    (9, 34, 21, "#00C8D7", 4.7, 3.6, True),
    (10, 36, 87, "#00E5A0", 5.1, 1.1, True),
    (11, 45, 25, "#F2F7FF", 4.3, 2.8, False),
    (12, 48, 81, "#FDE047", 3.5, 0.7, True),
    (13, 58, 36, "#00E5A0", 5.4, 2.0, True),
    (14, 65, 69, "#F2F7FF", 4.0, 3.9, False),
    (15, 71, 23, "#00C8D7", 4.9, 1.6, False),
    (16, 69, 89, "#F2F7FF", 3.7, 2.5, False),
]

_STARS_CSS = "\n".join(
    f".ps-{idx} {{ top: {top}%; left: {left}%; --star-color: {color}; --dur: {dur}s; --delay: {delay}s; }}"
    for idx, top, left, color, dur, delay, _ in _STARS_SPEC
)

_MASCOT_URI = _svg_data_uri(_MASCOT_SVG)
_SPARKLE_URI = _svg_data_uri(_SPARKLE_SVG)
_CLOUD_URI = _svg_data_uri(_CLOUD_SVG)
_CAMPUS_URI = _svg_data_uri(_CAMPUS_SVG)
_SIDEBAR_GRASS_URI = _svg_data_uri(_SIDEBAR_GRASS_SVG)


PIXEL_THEME_CSS = f"""
<style>
/* === 1. KANVAS LANGIT MALAM NAVY & LAYER DASAR === */
.stApp {{
    background: linear-gradient(180deg, #02132B 0%, #031A38 58%, #042044 100%);
    background-attachment: fixed;
    color: #F2F7FF;
}}

.stApp > header {{
    background: transparent !important;
    z-index: 6;
}}

/* Kontainer utama transparan; pastikan gelembung chat, hero, & input selalu di atas awan/bintang */
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {{
    background: transparent !important;
}}

[data-testid="stChatMessage"],
[data-testid="stBottom"],
.st-key-pixel_hero_shell,
.pixel-topbar-wrap {{
    position: relative;
    z-index: 2;
}}

[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(.pixel-bg-layer) {{
    position: static;
    z-index: 0;
    height: 0;
    margin: 0;
    padding: 0;
}}

/* === 2. SIDEBAR RETRO PIXEL COMPACT === */
section[data-testid="stSidebar"] {{
    background: #041E40 !important;
    border-right: 2px solid #00C8D7 !important;
    z-index: 5;
}}

.pixel-brand-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
}}

.pixel-mascot-icon {{
    width: 44px;
    height: 44px;
    flex-shrink: 0;
    background-image: url("{_MASCOT_URI}");
    background-size: contain;
    background-repeat: no-repeat;
    background-position: center;
    image-rendering: pixelated;
}}

.pixel-brand-title {{
    font-family: 'Pixelify Sans', monospace;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: #F2F7FF;
    line-height: 1.1;
}}

.pixel-brand-title span {{
    color: #00E5A0;
}}

.pixel-sidebar-grass {{
    width: 100%;
    height: 16px;
    margin-top: 0.75rem;
    background-image: url("{_SIDEBAR_GRASS_URI}");
    background-size: 100% 100%;
    background-repeat: no-repeat;
    image-rendering: pixelated;
}}

.st-key-sidebar_status_card,
.st-key-sidebar_retriever_card,
.st-key-sidebar_history_card {{
    background: #06264D;
    border: 2px solid #00C8D7;
    border-radius: 4px;
    padding: 0.72rem 0.82rem;
    box-shadow: 3px 3px 0 #021126;
}}

.st-key-sidebar_status_card {{
    border-color: #00E5A0;
}}

.st-key-sidebar_history_card {{
    max-height: 220px;
    overflow-y: auto;
    padding: 0.58rem 0.65rem;
}}

.st-key-sidebar_history_card button {{
    justify-content: flex-start !important;
    text-align: left !important;
    color: #A9BED5 !important;
    border: 1px solid transparent !important;
    border-radius: 4px !important;
    padding: 0.28rem 0.48rem !important;
    min-height: 2rem !important;
}}

.st-key-sidebar_history_card button:hover {{
    background: rgba(0, 200, 215, 0.14) !important;
    border-color: #00C8D7 !important;
    color: #F2F7FF !important;
}}

.st-key-sidebar_history_card button:has(strong) {{
    background: rgba(0, 229, 160, 0.14) !important;
    border-color: #00E5A0 !important;
    color: #00E5A0 !important;
}}

.st-key-new_chat_btn button {{
    background: #06264D !important;
    border: 2px solid #00E5A0 !important;
    border-radius: 4px !important;
    color: #F2F7FF !important;
    font-family: 'Pixelify Sans', monospace !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.03em;
    box-shadow: 3px 3px 0 #021126;
    transition: transform 0.12s ease, background 0.12s ease;
}}

.st-key-new_chat_btn button:hover {{
    background: #093566 !important;
    color: #00E5A0 !important;
    transform: translateY(-1px);
}}

/* === 3. HEADER ATAS & KOTAK SAMBUTAN PIXEL === */
.pixel-topbar-wrap {{
    display: flex;
    justify-content: center;
    margin-bottom: 0.35rem;
}}

.pixel-topbar {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 0.35rem 1.4rem;
    background: rgba(6, 38, 77, 0.92);
    border: 2px solid #00C8D7;
    border-top: none;
    border-radius: 0 0 6px 6px;
    font-family: 'Pixelify Sans', monospace;
    font-size: 0.9rem;
    letter-spacing: 0.06em;
    color: #F2F7FF;
    box-shadow: 0 3px 0 #021126;
}}

.pixel-topbar .accent-green {{
    color: #00E5A0;
    font-weight: 700;
}}

.pixel-topbar .accent-cyan {{
    color: #00C8D7;
}}

.st-key-pixel_hero_shell {{
    max-width: 780px;
    margin: 3.5vh auto 0 auto;
    padding: 0.25rem 0.5rem;
}}

.pixel-welcome-card {{
    position: relative;
    background: rgba(6, 38, 77, 0.90);
    border: 3px solid #00E5A0;
    border-radius: 4px;
    padding: 1.65rem 3.2rem 1.5rem 3.2rem;
    margin-bottom: 1.1rem;
    text-align: center;
    box-shadow:
        0 0 0 3px #031A38,
        0 0 0 5px rgba(0, 200, 215, 0.45),
        6px 6px 0 #021024;
}}

.pixel-sparkle-left,
.pixel-sparkle-right {{
    position: absolute;
    top: 50%;
    width: 24px;
    height: 24px;
    transform: translateY(-50%);
    background-image: url("{_SPARKLE_URI}");
    background-size: contain;
    background-repeat: no-repeat;
    image-rendering: pixelated;
    pointer-events: none;
    animation: pixelTwinkle 3.8s ease-in-out infinite;
}}

.pixel-sparkle-left {{ left: 18px; }}
.pixel-sparkle-right {{ right: 18px; animation-delay: 1.9s; }}

.pixel-welcome-title {{
    font-family: 'Pixelify Sans', monospace;
    font-size: clamp(1.55rem, 2.9vw, 2.25rem);
    font-weight: 700;
    line-height: 1.2;
    color: #F2F7FF;
    margin: 0 0 0.6rem 0;
    letter-spacing: 0.01em;
}}

.pixel-welcome-title .accent-uinsa {{
    color: #00E5A0;
}}

.pixel-welcome-sub {{
    font-size: 0.92rem;
    line-height: 1.5;
    color: #A9BED5;
    max-width: 600px;
    margin: 0 auto;
}}

/* === 4. INPUT CHAT & TOMBOL SARAN ARKADE === */
.st-key-hero_chat_input [data-testid="stChatInput"],
.st-key-bottom_chat_input [data-testid="stChatInput"],
.st-key-pending_chat_input [data-testid="stChatInput"] {{
    background: rgba(6, 38, 77, 0.94) !important;
    border: 2px solid #00E5A0 !important;
    border-radius: 6px !important;
    box-shadow: 4px 4px 0 #021126 !important;
}}

.st-key-hero_chat_input [data-testid="stChatInput"]:focus-within,
.st-key-bottom_chat_input [data-testid="stChatInput"]:focus-within {{
    border-color: #00C8D7 !important;
    box-shadow: 0 0 0 2px rgba(0, 229, 160, 0.35), 4px 4px 0 #021126 !important;
}}

.st-key-hero_chat_input [data-testid="stChatInput"] textarea,
.st-key-bottom_chat_input [data-testid="stChatInput"] textarea,
.st-key-pending_chat_input [data-testid="stChatInput"] textarea {{
    color: #F2F7FF !important;
}}

.st-key-hero_chat_input [data-testid="stChatInput"] textarea::placeholder,
.st-key-bottom_chat_input [data-testid="stChatInput"] textarea::placeholder,
.st-key-pending_chat_input [data-testid="stChatInput"] textarea::placeholder {{
    color: #A9BED5 !important;
}}

/* Tombol Enter aktif (prompt terisi & model siap): hijau neon */
.st-key-hero_chat_input [data-testid="stChatInputSubmitButton"],
.st-key-bottom_chat_input [data-testid="stChatInputSubmitButton"],
.st-key-pending_chat_input [data-testid="stChatInputSubmitButton"] {{
    background: #00E5A0 !important;
    color: #031A38 !important;
    border-radius: 4px !important;
    border: 1px solid #00C8D7 !important;
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}}

.st-key-hero_chat_input [data-testid="stChatInputSubmitButton"]:hover:not(:disabled),
.st-key-bottom_chat_input [data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {{
    background: #2BF4B6 !important;
}}

/* Tombol Enter nonaktif (prompt kosong atau model sedang berjalan): abu-abu */
.st-key-hero_chat_input [data-testid="stChatInputSubmitButton"]:disabled,
.st-key-bottom_chat_input [data-testid="stChatInputSubmitButton"]:disabled,
.st-key-pending_chat_input [data-testid="stChatInputSubmitButton"],
.st-key-hero_chat_input [data-testid="stChatInputSubmitButton"][aria-disabled="true"],
.st-key-bottom_chat_input [data-testid="stChatInputSubmitButton"][aria-disabled="true"],
.st-key-hero_chat_input [data-testid="stChatInput"]:has(textarea:placeholder-shown) [data-testid="stChatInputSubmitButton"],
.st-key-bottom_chat_input [data-testid="stChatInput"]:has(textarea:placeholder-shown) [data-testid="stChatInputSubmitButton"] {{
    background: #475569 !important;
    color: #CBD5E1 !important;
    border: 1px solid #64748B !important;
    cursor: not-allowed !important;
    opacity: 0.85 !important;
}}

.st-key-hero_suggestions_box {{
    margin-top: 0.85rem;
}}

.st-key-hero_suggestions_box button {{
    background: rgba(6, 38, 77, 0.92) !important;
    border: 2px solid #00C8D7 !important;
    border-radius: 4px !important;
    color: #F2F7FF !important;
    font-size: 0.84rem !important;
    box-shadow: 3px 3px 0 #021126;
    transition: transform 0.12s ease, border-color 0.12s ease;
}}

.st-key-hero_suggestions_box button:hover {{
    border-color: #00E5A0 !important;
    color: #00E5A0 !important;
    transform: translateY(-1px);
}}

/* === 5. GELEMBUNG CHAT AKTIF (KONTRAS TINGGI DI ATAS KAMPUS) === */
[class*="st-key-chat_bubble_assistant_"] {{
    background: rgba(6, 38, 77, 0.94);
    border: 2px solid #00C8D7;
    border-radius: 4px;
    padding: 0.85rem 1.05rem 0.6rem 1.05rem;
    box-shadow: 4px 4px 0 #021126;
}}

[class*="st-key-chat_bubble_user_"] {{
    background: rgba(5, 51, 66, 0.94);
    border: 2px solid #00E5A0;
    border-radius: 4px;
    padding: 0.72rem 1.0rem;
    box-shadow: 4px 4px 0 #021126;
}}

/* === 6. LATAR ANIMASI PIXEL-ART (POINTER-EVENTS: NONE, GPU OPTIMIZED) === */
.pixel-bg-layer {{
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    overflow: hidden;
    user-select: none;
}}

.pixel-stars-layer {{
    position: absolute;
    inset: 0;
}}

/* Bintang titik pixel murni */
.pixel-star-dot {{
    position: absolute;
    width: 3px;
    height: 3px;
    background: var(--star-color, #F2F7FF);
    will-change: opacity;
    animation: pixelTwinkle var(--dur, 4.2s) ease-in-out var(--delay, 0s) infinite;
}}

/* Bintang plus (+) 8-bit murni */
.pixel-star-plus {{
    position: absolute;
    width: 7px;
    height: 7px;
    will-change: opacity;
    animation: pixelTwinkle var(--dur, 4.6s) ease-in-out var(--delay, 0s) infinite;
}}

.pixel-star-plus::before,
.pixel-star-plus::after {{
    content: "";
    position: absolute;
    background: var(--star-color, #00E5A0);
}}

.pixel-star-plus::before {{
    left: 3px;
    top: 0;
    width: 1px;
    height: 7px;
}}

.pixel-star-plus::after {{
    top: 3px;
    left: 0;
    width: 7px;
    height: 1px;
}}

{_STARS_CSS}

/* Bintang jatuh pixel jarang (~26 detik) */
.pixel-shooting-star {{
    position: absolute;
    top: 13%;
    left: 74%;
    width: 48px;
    height: 3px;
    background: linear-gradient(90deg, #FFFFFF 0%, #00E5A0 28%, rgba(0, 200, 215, 0.45) 68%, transparent 100%);
    opacity: 0;
    will-change: transform, opacity;
    animation: pixelShoot 26s linear 5s infinite;
}}

/* Awan pixel bergerak pelan dari kanan ke kiri */
.pixel-cloud {{
    position: absolute;
    left: 0;
    background-image: url("{_CLOUD_URI}");
    background-size: contain;
    background-repeat: no-repeat;
    image-rendering: pixelated;
    will-change: transform;
    animation: pixelCloudDrift var(--cloud-dur, 72s) linear var(--cloud-delay, 0s) infinite;
}}

.pixel-cloud-bg-1 {{ top: 20%; width: 112px; height: 52px; opacity: 0.78; --cloud-dur: 82s; --cloud-delay: -56s; }}
.pixel-cloud-bg-2 {{ top: 28%; width: 96px;  height: 45px; opacity: 0.72; --cloud-dur: 70s; --cloud-delay: -18s; }}
.pixel-cloud-fg-1 {{ top: 60%; width: 104px; height: 48px; opacity: 0.88; --cloud-dur: 54s; --cloud-delay: -38s; }}
.pixel-cloud-fg-2 {{ top: 56%; width: 88px;  height: 41px; opacity: 0.84; --cloud-dur: 46s; --cloud-delay: -8s; }}

/* Ilustrasi statis UINSA Twin Towers di bawah-tengah area utama */
.pixel-campus-wrap {{
    position: absolute;
    bottom: 0;
    left: 0;
    right: 0;
    display: flex;
    justify-content: center;
    align-items: flex-end;
}}

.pixel-campus-art {{
    width: 100%;
    height: 235px;
    background-image: url("{_CAMPUS_URI}");
    background-size: auto 100%;
    background-position: center bottom;
    background-repeat: no-repeat;
    image-rendering: pixelated;
}}

@media (min-width: 992px) {{
    /* Geser pusat Twin Towers sejajar area chat utama (di kanan sidebar) */
    .pixel-campus-wrap {{
        padding-left: 16rem;
    }}
}}

@keyframes pixelCloudDrift {{
    0%   {{ transform: translate3d(104vw, 0, 0); }}
    100% {{ transform: translate3d(-180px, 0, 0); }}
}}

@keyframes pixelTwinkle {{
    0%, 100% {{ opacity: 0.22; }}
    50%      {{ opacity: 1.0; }}
}}

@keyframes pixelShoot {{
    0%, 91%  {{ opacity: 0; transform: translate3d(0, 0, 0) rotate(-26deg); }}
    92.5%    {{ opacity: 0.95; }}
    96%      {{ opacity: 0; transform: translate3d(-260px, 130px, 0) rotate(-26deg); }}
    100%     {{ opacity: 0; transform: translate3d(-260px, 130px, 0) rotate(-26deg); }}
}}

/* === 7. RESPONSIVITAS MOBILE & AKSESIBILITAS REDUCED-MOTION === */
@media (max-width: 768px) {{
    .pixel-cloud-bg-2,
    .pixel-cloud-fg-2,
    .pixel-shooting-star,
    .pixel-sparkle-left,
    .pixel-sparkle-right {{
        display: none;
    }}
    .pixel-welcome-card {{
        padding: 1.25rem 1rem;
    }}
    .pixel-campus-art {{
        height: 145px;
    }}
}}

@media (prefers-reduced-motion: reduce) {{
    .pixel-cloud,
    .pixel-star-dot,
    .pixel-star-plus,
    .pixel-sparkle-left,
    .pixel-sparkle-right,
    .pixel-shooting-star {{
        animation: none !important;
    }}
    .pixel-cloud-bg-1 {{ transform: translate3d(20vw, 0, 0); }}
    .pixel-cloud-bg-2 {{ transform: translate3d(78vw, 0, 0); }}
    .pixel-cloud-fg-1 {{ transform: translate3d(24vw, 0, 0); }}
    .pixel-cloud-fg-2 {{ transform: translate3d(82vw, 0, 0); }}
    .pixel-shooting-star {{ display: none; }}
}}
</style>
"""


def pixel_mascot_html() -> str:
    """Maskot robot 8-bit minimalis untuk sidebar kiri (berbasis CSS background-image)."""
    return '<div class="pixel-mascot-icon" aria-hidden="true"></div>'


def pixel_sparkle_left_html() -> str:
    """Kilau bintang pixel kiri pada kartu sambutan."""
    return '<div class="pixel-sparkle-left" aria-hidden="true"></div>'


def pixel_sparkle_right_html() -> str:
    """Kilau bintang pixel kanan pada kartu sambutan."""
    return '<div class="pixel-sparkle-right" aria-hidden="true"></div>'


def pixel_twinkling_stars_html() -> str:
    """Bintang-bintang pixel tipis tersebar jarang dengan durasi & jeda tak serempak."""
    parts = ['<div class="pixel-stars-layer">']
    for idx, *_rest, is_plus in _STARS_SPEC:
        cls = "pixel-star-plus" if is_plus else "pixel-star-dot"
        parts.append(f'<div class="{cls} ps-{idx}"></div>')
    parts.append("</div>")
    return "".join(parts)


def pixel_shooting_star_html() -> str:
    """Satu bintang jatuh pixel halus dengan interval jarang (~26 detik)."""
    return '<div class="pixel-shooting-star"></div>'


def pixel_clouds_html() -> str:
    """Empat awan pixel-art bergerak pelan dari kanan ke kiri (2 latar, 2 depan)."""
    return (
        '<div class="pixel-cloud pixel-cloud-bg-1"></div>'
        '<div class="pixel-cloud pixel-cloud-bg-2"></div>'
        '<div class="pixel-cloud pixel-cloud-fg-1"></div>'
        '<div class="pixel-cloud pixel-cloud-fg-2"></div>'
    )


def pixel_campus_html() -> str:
    """Ilustrasi 8-bit statis UINSA Integrated Twin Towers + siluet kota + pohon + rumput."""
    return '<div class="pixel-campus-wrap"><div class="pixel-campus-art"></div></div>'


def pixel_sidebar_grass_html() -> str:
    """Aksen rumput pixel minimalis di bagian bawah sidebar."""
    return '<div class="pixel-sidebar-grass" aria-hidden="true"></div>'


def build_animated_background() -> str:
    """Menggabungkan seluruh lapisan dekoratif non-interaktif (stars, shooting star, clouds, Twin Towers)."""
    return (
        '<div class="pixel-bg-layer" aria-hidden="true">'
        f"{pixel_twinkling_stars_html()}"
        f"{pixel_shooting_star_html()}"
        f"{pixel_clouds_html()}"
        f"{pixel_campus_html()}"
        "</div>"
    )
