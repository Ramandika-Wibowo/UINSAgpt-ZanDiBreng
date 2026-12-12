# UINsaGPT — Design System (`DESIGN.md`)

> Mengikuti konvensi 9 bagian `VoltAgent/awesome-design-md` untuk arah visual **Minimalist Retro Pixel Art** bernuansa game arkade 8-bit dengan landmark **UINSA Integrated Twin Towers**.

## 1. Visual Theme & Atmosphere
- **Direction:** Minimalist 8-bit Retro Pixel Art — suasana malam langit biru dongker tenang dengan nuansa nostalgia game klasik tanpa dekorasi berlebihan.
- **Hierarchy:** Chatbot dan keterbacaan teks tetap menjadi fokus utama; latar animasi (awan lambat, bintang berkedip halus, bintang jatuh jarang, dan siluet **UINSA Twin Towers** statis di bawah-tengah) bersifat atmosferik dan non-interaktif (`pointer-events: none`).

## 2. Color Palette & Roles
| Role | Token | Hex | Usage |
|---|---|---|---|
| Night Sky Canvas | `bg-primary` | `#031A38` | Latar utama langit malam |
| Panel Surface | `bg-secondary` | `#06264D` | Sidebar, kartu sambutan, gelembung chat, input |
| Primary Accent | `accent-green` | `#00E5A0` | Border hero, tombol kirim, status aktif, sorotan `UINSA` |
| Secondary Accent | `accent-cyan` | `#00C8D7` | Border kartu sidebar, link, aksen siluet & tombol saran |
| Main Ink | `text-primary` | `#F2F7FF` | Judul, isi jawaban, label utama |
| Secondary Ink | `text-secondary` | `#A9BED5` | Deskripsi, caption, metadata chunk |
| Sparkle Accent | `accent-gold` | `#FDE047` | Bintang kilau kecil 4-sudut pada kartu sambutan |
| Campus White/Teal | `tower-white` / `tower-teal` | `#E6F2FA` / `#18A8B5` | Ilustrasi 8-bit UINSA Twin Towers |

## 3. Typography Rules
- **Display / Headings:** `Pixelify Sans` (Google Fonts) — karakter pixel arkade yang tetap tajam dan mudah dibaca pada ukuran 16px–36px.
- **Body / Chat Answers:** `Inter` — keterbacaan optimal untuk jawaban akademik panjang.
- **Code / Metadata / Chunks:** `JetBrains Mono` — angka skor RRF/FAISS/BM25 dan jumlah chunk.

## 4. Component Stylings
- **Pixel Cards & Hero Box:** Sudut tegas (`2px–4px`), garis tepi 2px solid `#00E5A0` atau `#00C8D7` dengan bayangan piksel bertingkat (`box-shadow` tanpa blur berlebihan).
- **Buttons & Suggestion Chips:** Tombol bergaya arkade kompak dengan border cyan `#00C8D7`, hover berubah ke `#00E5A0` dengan pergeseran mikro `translateY(-1px)`.
- **Chat Input:** Kotak persegi panjang berbingkai piksel `#00E5A0`, placeholder `#A9BED5`, tombol kirim hijau neon `#00E5A0` dengan ikon gelap `#031A38` kontras tinggi.
- **Sidebar Cards:** Latar `#06264D` dengan border tipis `#00C8D7` dan indikator status model hijau `#00E5A0`.

## 5. Layout Principles
- **Two-Pane Structure:** Sidebar kiri kompak (`~270px`) + area chat utama lega agar langit malam dan Twin Towers di bagian bawah tetap bernapas.
- **Empty State:** Header atas terpusat + kotak sambutan di tengah + `chat_input` + baris 4 tombol saran arkade di atas siluet Twin Towers.
- **Active Chat State:** Gelembung percakapan semi-opak `#06264D` (`92%` opacity) agar jawaban selalu kontras penuh meski melintasi siluet gedung.

## 6. Depth & Elevation
- **Layer 0 (`z-index: 0`):** Langit malam `#031A38`, bintang, bintang jatuh, awan, siluet kota, UINSA Twin Towers, pohon, dan rumput (`position: fixed; pointer-events: none`).
- **Layer 1 (`z-index: 1`):** Konten utama Streamlit, kotak sambutan, gelembung chat, dan `chat_input`.
- **Layer 2 (`z-index: 2`):** Sidebar kontrol dan header Streamlit.

## 7. Do's and Don'ts
- **Do:** Gunakan `shape-rendering="crispEdges"` pada seluruh SVG pixel-art; gunakan transformasi GPU (`translate3d`, `opacity`) untuk animasi ringan; hormati `prefers-reduced-motion`.
- **Don't:** Jangan gunakan foto bangunan nyata; jangan menambahkan glow neon berat, gradien kompleks, atau partikel berlebihan; jangan mengubah pipeline RAG/inferensi backend.

## 8. Responsive Behavior
- **Desktop (`> 1024px`):** Seluruh 4 awan, bintang, bintang jatuh, dan siluet Twin Towers penuh tampil proporsional.
- **Tablet & Mobile (`<= 768px`):** Sembunyikan awan ekstra dan bintang jatuh, perkecil tinggi siluet Twin Towers agar fokus penuh pada input chat dan keterbacaan jawaban.

## 9. Agent Prompt Guide
- **Quick Tokens:** `#031A38` canvas, `#06264D` surface, `#00E5A0` primary neon green, `#00C8D7` cyan border, `#F2F7FF` text, `#A9BED5` muted text.
- **Framework Mapping (Streamlit 1.68):** Konfigurasi warna & font di `.streamlit/config.toml`; latar animasi & gaya piksel terisolasi di `src/pixel_theme.py` dan disuntikkan lewat `st.html()` di `app.py`.
