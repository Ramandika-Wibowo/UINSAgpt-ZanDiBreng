# UinsaGPT — Chatbot Tanya-Jawab Informasi UINSA Surabaya

**UinsaGPT** adalah sistem tanya-jawab (*Question Answering*) domain informasi **Universitas Islam Negeri Sunan Ampel (UINSA) Surabaya** berbasis **Fine-Tuned `Wikidepia/IndoT5-base` (Model V14)** dan **Hybrid RAG** (**FAISS** dense vector + **BM25** lexical search dengan **Reciprocal Rank Fusion / RRF**) serta antarmuka **Streamlit** bergaya *Minimalist Retro Pixel Art*.

---

## Arsitektur & Fitur Utama (V14)

1. **Basis Pengetahuan 17 Dokumen Multi-Sumber (`data/raw/` → 261 Chunk)**
   - Bersumber dari `uinsa.ac.id`, direktori profil resmi `uinsa.ac.id/dosen` (713 profil pendidikan & spesialisasi dosen), Kemenag RI (KMA UKT PTKIN), LPDP, SNPMB, dan rujukan publik transportasi/peringkat kampus: profil & sejarah 1961–2013, 11 periode Rektor, riwayat Wakil Rektor (2018–2030) & Dekan/Wadek FST (2014–2030), jajaran Rektorat & Biro, Dekanat 10 Fakultas + Pascasarjana, 78+ Prodi lengkap (Kaprodi, Sekprodi, Kepala Laboratorium), lokasi & transportasi Suroboyo Bus Kampus 1 & 2, jalur & alur registrasi PMB lengkap (SNBP, SNBT, SPAN-PTKIN, UM-PTKIN, Mandiri), rincian kisaran UKT Kelompok 1–7 per Fakultas + Tarisa, Beasiswa BIB Kemenag–LPDP & KIP-K, layanan IT/PUSTIPD, SKEK/SKPI, ULT, banding UKT/cuti, direktori dosen terpadu 73 Prodi, gelar akademik & profil lulusan, serta status akreditasi resmi terstruktur per-prodi (`47+` prodi + institusi).
2. **Preprocessing & Normalisasi Domain UINSA (`src/text_utils.py`)**
   - Pembersihan teks otomatis (termasuk normalisasi apostrof seperti `syari'ah → syariah`), ekspansi dua arah 90+ singkatan/alias kampus (`FST`/`Saintek`, `FEBI`, `FTK`/`FTIK`, `FSH`, `FDK`, `FUF`, `FAHUM`, `FPK`, `FISIP`, `FK`, `Sisfo`, `Ilkom`, `SIAKAD`, `Tarisa`, `SKEK`, `SKPI`, `BIB`, `PUSTIPD`, `Kalab`, `KTM`, dll.), dan chunking berbasis bagian.
3. **Hybrid Retrieval + Anti-Halusinasi (`src/build_index.py` & `src/rag_engine.py`)**
   - **FAISS** (`intfloat/multilingual-e5-small`) + **BM25Okapi** digabung via **RRF** (`rrf_k=5`, bobot BM25 `2.5x`) dengan prioritas topik, penjaminan daftar terstruktur utuh (Kaprodi/Sekprodi, daftar dosen per prodi, daftar prodi per fakultas), dan penguncian profil pendidikan dosen.
   - **Guard Anti-Halusinasi:** menolak kueri kampus luar, prodi/jabatan fiktif, data privat/PII, dan rincian tarif yang tidak dipublikasikan dengan *"Informasi tidak tersedia pada dokumen referensi UINSA."*
4. **Fine-Tuned IndoT5-base V14 (`notebooks/finetuning_indoT5_UINSAGPT_v14.ipynb`)**
   - Dilatih pada `data/dataset/Dataset_Uinsa14.csv` (**3.577 baris**; seimbang ~23–25% contoh negatif anti-halusinasi) dengan `suppress_tokens` untuk `<extra_id_0..99>` dan `no_repeat_ngram_size=5` di `generation_config.json`.
   - **Antarmuka Retro Pixel Art (`app.py`, `src/pixel_theme.py`, `DESIGN.md`):** latar animasi langit malam 8-bit, UINSA Twin Towers, awan/bintang bergerak ringan, serta **Mock Mode Otomatis** bila bobot lokal belum dipasang.

---

## Ringkasan Evaluasi Model (Partisi Testing Colab)

| Versi | Dokumen / Chunk | Best Val Loss | Exact Match (%) | SacreBLEU | ROUGE-L (%) | Token F1 Positif (%) | Token F1 Singkat (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| V8 | 8 / 46 | 1.5453 | - | 29.97 | 39.80 | 49.12 | 54.10 |
| V9 | 8 / 46 | 1.5108 | - | 30.06 | 40.68 | 49.99 | 56.97 |
| V11 | 10 / 130 | 1.0282 | - | 34.96 | 42.15 | 57.33 | 49.63 |
| V12 | 12 / 142 | 0.7278 | - | 37.78 | 43.33 | 61.23 | 60.17 |
| V13 | 13 / 227 | 0.5315 | 9.95 | 38.75 | 47.65 | 62.25 | 64.02 |
| **V14 (Aktif)** | **15 / 251** | **0.4082** | **24.25** | **42.90** | **53.89** | **68.65** | **68.63** |

**Metrik Klasifikasi & RAG End-to-End V14 (`n=334`):**
- **Klasifikasi:** Accuracy `70.06%` · Precision `75.59%` · Recall `88.84%` · F1-Score `81.68%` · ROC-AUC `66.05%`
- **RAG (`251` chunk):** Context Precision@3 `94.32%` · Context Recall@3 `94.55%` · Faithfulness `95.46%` · Answer Relevance `78.20%`

---

## Struktur Repositori

```text
uinsagpt/
├── app.py                                   # Antarmuka web Streamlit Retro Pixel Art (Model V14)
├── DESIGN.md                                # Spesifikasi visual Minimalist Retro Pixel Art
├── .streamlit/config.toml                   # Konfigurasi tema & font Streamlit
├── data/
│   ├── raw/                                 # 17 dokumen referensi resmi UINSA & multi-sumber (.txt)
│   └── dataset/
│       └── Dataset_Uinsa14.csv              # Dataset QA final V14 (3.577 baris)
├── models/
│   └── uinsagpt_model/.gitkeep              # Lokasi ekstrak bobot uinsagpt_model_v14.zip
├── notebooks/
│   └── finetuning_indoT5_UINSAGPT_v14.ipynb # Notebook fine-tuning & 20 metrik evaluasi Colab V14
├── src/
│   ├── __init__.py
│   ├── pixel_theme.py                       # Tema CSS & aset animasi 8-bit Twin Towers
│   ├── text_utils.py
│   ├── build_index.py
│   ├── rag_engine.py
│   └── evaluate.py
├── tests/
│   ├── test_rag_guards.py                   # Tes regresi guard RAG & normalisasi
│   └── test_ui_app.py                       # Tes headless AppTest antarmuka Streamlit
├── vectorstore/                             # Indeks Hybrid FAISS + BM25 (261 chunk)
├── requirements.txt
├── requirements_colab.txt
└── README.md
```

---

## Cara Menjalankan di Lokal

1. **Siapkan environment & dependensi:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Pasang bobot model hasil Colab V14** *(bobot `.safetensors` tidak disertakan di GitHub commit karena melebihi batas 100 MB)*:
   - **Lokal:** Latih via `notebooks/finetuning_indoT5_UINSAGPT_v14.ipynb` di Google Colab (GPU T4/A100) lalu ekstrak file model dari `uinsagpt_model_v14.zip` ke `models/uinsagpt_model/`.
   - **Streamlit Community Cloud (Otomatis):** Unggah `uinsagpt_model_v14.zip` ke **GitHub Releases** dengan tag `v14-model` (URL default otomatis diunduh ke `/tmp` dengan `low_cpu_mem_usage=True`; tambahkan `UINSAGPT_LOW_MEM = "1"` di Secrets bila butuh mode hemat RAM `bfloat16`), **atau** unggah model ke Hugging Face Hub lalu isi `UINSAGPT_MODEL_REPO = "<user>/<repo>"` (atau `UINSAGPT_MODEL_URL = "https://..."`) pada menu **Settings → Secrets** Streamlit Cloud.
   - *(Opsional)* Tanpa bobot pun aplikasi tetap bisa dibuka dalam **Mock Mode**.
3. **Bangun ulang indeks RAG (bila dokumen `data/raw/` diubah):**
   ```powershell
   python -m src.build_index
   ```
4. **Jalankan uji regresi & evaluasi:**
   ```powershell
   python tests/test_rag_guards.py
   python tests/test_ui_app.py
   python -m src.evaluate --mock --max-samples 20
   ```
5. **Jalankan aplikasi Streamlit:**
   ```powershell
   streamlit run app.py
   ```
