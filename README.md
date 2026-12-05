# UinsaGPT — Chatbot Tanya-Jawab Informasi UINSA Surabaya

**UinsaGPT** adalah sistem tanya-jawab (*Question Answering*) domain informasi **Universitas Islam Negeri Sunan Ampel (UINSA) Surabaya** berbasis arsitektur **Fine-Tuned `Wikidepia/IndoT5-base`** dan **Hybrid RAG** (**FAISS** dense vector + **BM25** lexical search dengan **Reciprocal Rank Fusion / RRF**) serta antarmuka interaktif **Streamlit**.

---

## Arsitektur & Fitur Utama

1. **Preprocessing & Normalisasi Domain UINSA (`src/text_utils.py`)**
   - Pembersihan teks otomatis untuk dokumen `.txt` dan `.pdf`.
   - Ekspansi dua arah singkatan khas UINSA (`FST`, `FEBI`, `FTIK`, `FSH`, `FDK`, `FUF`, `FAH`, `FPK`, `FISIP`, `FK`, `Kampus A. Yani`, `Gunung Anyar`, `SIAKAD`, `SPAN-PTKIN`, dll.).
   - Pemecahan dokumen (*chunking*) berbasis kata (~250 kata dengan *overlap* 50 kata).
2. **Hybrid Retrieval (`src/build_index.py` & `src/rag_engine.py`)**
   - **Dense Retrieval:** FAISS (`IndexFlatIP`) dengan model embedding `intfloat/multilingual-e5-small` (menggunakan prefix `passage:` dan `query:`).
   - **Lexical Retrieval:** `BM25Okapi` agar nama pejabat, kode prodi, dan singkatan UINSA tertangkap akurat.
   - **Reciprocal Rank Fusion (RRF):** Menggabungkan peringkat FAISS dan BM25 menjadi daftar konteks `top_k` paling relevan.
3. **Fine-Tuned IndoT5-base & Anti-Halusinasi (`notebooks/train_uinsagpt_colab.ipynb`)**
   - Dilatih di Google Colab (GPU T4) dengan format input `"jawab pertanyaan berdasarkan konteks: {pertanyaan} konteks: {konteks}"`.
   - Mencakup contoh negatif (`"Informasi tidak tersedia pada dokumen referensi UINSA."`) agar model tidak berhalusinasi saat konteks tidak memuat jawaban.
   - Inferensi deterministik (`do_sample=False`, `num_beams=4`).
4. **Mock Mode Otomatis (`src/rag_engine.py` & `app.py`)**
   - Jika folder `models/uinsagpt_model/` belum berisi bobot model hasil Colab, aplikasi otomatis berjalan dalam **Mock Mode** menggunakan ekstraksi kalimat dari konteks teratas agar tampilan UI Streamlit tetap dapat diuji di lokal.

---

## Struktur Proyek

```text
uinsagpt/
├── data/
│   ├── raw/                     # Dokumen resmi UINSA (.txt / .pdf)
│   └── dataset/                 # Dataset QA format JSONL (train, val, test)
├── models/
│   └── uinsagpt_model/          # Tempat meletakkan model hasil fine-tuning Colab
├── vectorstore/                 # Penyimpanan indeks FAISS & BM25
├── notebooks/
│   └── train_uinsagpt_colab.ipynb
├── src/
│   ├── __init__.py
│   ├── text_utils.py
│   ├── build_index.py
│   ├── rag_engine.py
│   └── evaluate.py
├── app.py
├── requirements.txt
├── requirements_colab.txt
└── README.md
```

---

## Panduan Langkah demi Langkah (Colab -> Lokal Streamlit)

### Tahap 1: Uji Tampilan Lokal dalam Mock Mode (Sebelum Training)

1. Masuk ke folder proyek dan buat *virtual environment* Python:
   ```bash
   cd uinsagpt
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate
   ```
2. Instal dependensi lokal:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit langsung (otomatis masuk **Mock Mode** karena `models/uinsagpt_model/` masih kosong):
   ```bash
   streamlit run app.py
   ```
   > Pada sidebar akan tampil status **Mock Mode (Simulasi Lokal)** dan Anda dapat menguji chat, slider `top_k`, expander `Sumber Referensi Dokumen`, serta tombol `Reset Percakapan`.

---

### Tahap 2: Siapkan Dokumen & Dataset Lengkap

1. Tambahkan dokumen resmi UINSA (`.txt` atau `.pdf`) ke folder `data/raw/`.
2. Lengkapi dataset `data/dataset/train.jsonl`, `val.jsonl`, dan `test.jsonl` dengan format JSONL per baris:
   ```json
   {"id": "train_001", "question": "...", "context": "...", "answer": "...", "is_negative": false}
   ```
   Pastikan tetap menyertakan contoh negatif berlabel `"Informasi tidak tersedia pada dokumen referensi UINSA."`.

---

### Tahap 3: Fine-Tuning Model di Google Colab (GPU T4)

1. Unggah folder proyek `uinsagpt/` (khususnya `data/dataset/` dan `notebooks/train_uinsagpt_colab.ipynb`) ke Google Drive pada path `/content/drive/MyDrive/uinsagpt`.
2. Buka `notebooks/train_uinsagpt_colab.ipynb` di Google Colab.
3. Aktifkan GPU melalui **Runtime > Change runtime type > T4 GPU**.
4. Jalankan seluruh sel secara berurutan:
   - Mount Google Drive & instal paket Colab (`requirements_colab.txt`).
   - Tokenisasi dataset dan fine-tuning `Wikidepia/IndoT5-base` dengan `Seq2SeqTrainer`.
   - Cek grafik **Training Loss vs Validation Loss**.
   - Evaluasi otomatis metrik **Exact Match**, **Token F1-Score**, dan **ROUGE-L** pada `test.jsonl`, termasuk uji pertanyaan negatif.
5. Unduh file arsip `uinsagpt_model.zip` dari Google Drive (`/content/drive/MyDrive/uinsagpt/uinsagpt_model.zip`).

---

### Tahap 4: Pasang Model & Bangun Indeks Hybrid RAG di Lokal

1. Ekstrak seluruh isi `uinsagpt_model.zip` ke dalam folder lokal:
   ```text
   uinsagpt/models/uinsagpt_model/
   ├── config.json
   ├── generation_config.json
   ├── model.safetensors (atau pytorch_model.bin)
   ├── spiece.model / tokenizer.json
   └── tokenizer_config.json
   ```
2. Bangun indeks **FAISS + BM25** dari dokumen di `data/raw/`:
   ```bash
   python -m src.build_index
   ```
   Indeks akan tersimpan di `vectorstore/` (`faiss_index.bin`, `bm25_index.pkl`, `chunks.json`, `index_meta.json`).

---

### Tahap 5: Evaluasi Model di Lokal

Jalankan evaluasi terhadap `data/dataset/test.jsonl`:

```bash
# Evaluasi menggunakan konteks referensi test.jsonl:
python -m src.evaluate

# Evaluasi end-to-end dengan Hybrid RAG:
python -m src.evaluate --use-rag --top-k 3

# Uji pipeline evaluasi dalam Mock Mode:
python -m src.evaluate --mock
```

---

### Tahap 6: Jalankan UinsaGPT Penuh di Streamlit

```bash
streamlit run app.py
```

Di sidebar, status model otomatis berubah menjadi **Active Fine-Tuned Model** dan retriever menampilkan **Hybrid Search (FAISS + BM25 RRF)**.
