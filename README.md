# UinsaGPT — Chatbot Tanya-Jawab Informasi UINSA Surabaya

**UinsaGPT** adalah sistem tanya-jawab (*Question Answering*) domain informasi **Universitas Islam Negeri Sunan Ampel (UINSA) Surabaya** berbasis **Fine-Tuned `Wikidepia/IndoT5-base` (Model V12)** dan **Hybrid RAG** (**FAISS** dense vector + **BM25** lexical search dengan **Reciprocal Rank Fusion / RRF**) serta antarmuka **Streamlit**.

---

## Arsitektur & Fitur Utama (V12)

1. **Basis Pengetahuan Resmi 12 Dokumen (`data/raw/` → 142 Chunk)**
   - Bersumber dari `uinsa.ac.id` dan direktori dosen `lecturer.uinsa.ac.id`: profil & sejarah universitas, jajaran Rektorat & Biro, Dekanat 10 Fakultas + Pascasarjana, 78+ Prodi lengkap beserta Kaprodi & Sekprodi, lokasi Kampus 1 A. Yani & Kampus 2 Gunung Anyar, PMB/UKT/Tarisa/beasiswa, pedoman akademik & ekosistem digital, fasilitas/Ma'had/UKM, tanggal lahir & tahun berdiri universitas/fakultas/prodi, direktori 824+ dosen & Guru Besar, gelar akademik & profil lulusan (*Integrated Twin Towers: Smart, Pious, and Honorable*), akreditasi prodi, Turnitin, bebas pustaka, yudisium, IO UINSA, dan Satgas PPKS.
2. **Preprocessing & Normalisasi Domain UINSA (`src/text_utils.py`)**
   - Pembersihan teks otomatis, ekspansi dua arah 80+ singkatan/alias kampus (`FST`/`Saintek`, `FEBI`, `FTK`/`FTIK`, `FSH`, `FDK`, `FUF`, `FAHUM`, `FPK`, `FISIP`, `FK`, `Sisfo`, `Ilkom`, `SIAKAD`, `Tarisa`, `MBKM`, `OBE`, `PPKS`, dll.), dan chunking berbasis bagian.
3. **Hybrid Retrieval + Anti-Halusinasi (`src/build_index.py` & `src/rag_engine.py`)**
   - **FAISS** (`intfloat/multilingual-e5-small`) + **BM25Okapi** digabung via **RRF** (`rrf_k=5`, bobot BM25 `2.5x`) dengan prioritas topik dan pemfokus konteks otomatis untuk daftar Kaprodi/Sekprodi, gelar per prodi, serta UKT FK.
   - **Guard Anti-Halusinasi:** menolak kueri kampus luar, prodi fiktif, data privat/PII, dan rincian tarif yang tidak dipublikasikan dengan *"Informasi tidak tersedia pada dokumen referensi UINSA."*
4. **Fine-Tuned IndoT5-base V12 (`notebooks/finetuning_indoT5_UINSAGPT_v12.ipynb`)**
   - Dilatih pada `data/dataset/Dataset_Uinsa12.csv` (**1.851 baris**; `Training: 1.507`, `Validation: 175`, `Testing: 169`) dengan `suppress_tokens` untuk `<extra_id_0..99>` dan `no_repeat_ngram_size=5` di `generation_config.json`.
   - **Mock Mode Otomatis:** jika bobot belum dipasang di `models/uinsagpt_model/`, aplikasi tetap dapat dijalankan dalam simulasi ekstraktif lokal.

---

## Ringkasan Evaluasi Model (Partisi Testing Colab)

| Versi | Dokumen | Best Val Loss | SacreBLEU | ROUGE-L (%) | Token F1 Positif (%) | Token F1 Singkat (%) | Recall Faktual (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| V8 | 8 | 1.5453 | 29.97 | 39.80 | 49.12 | 54.10 | ~88.00 |
| V9 | 8 | 1.5108 | 30.06 | 40.68 | 49.99 | 56.97 | 91.87 |
| V11 | 10 | 1.0282 | 34.96 | 42.15 | 57.33 | 49.63 | 100.00 |
| **V12 (Aktif)** | **12** | **0.7278** | **37.78** | **43.33** | **61.23** | **60.17** | **100.00** |

---

## Struktur Repositori

```text
uinsagpt/
├── app.py                                   # Antarmuka web Streamlit (Model V12)
├── data/
│   ├── raw/                                 # 12 dokumen resmi UINSA (.txt)
│   └── dataset/
│       └── Dataset_Uinsa12.csv              # Dataset QA final V12 (1.851 baris)
├── models/
│   └── uinsagpt_model/.gitkeep              # Lokasi ekstrak bobot uinsagpt_model_v12.zip
├── notebooks/
│   └── finetuning_indoT5_UINSAGPT_v12.ipynb # Notebook fine-tuning & evaluasi Colab V12
├── src/
│   ├── __init__.py
│   ├── text_utils.py
│   ├── build_index.py
│   ├── rag_engine.py
│   └── evaluate.py
├── tests/
│   └── test_rag_guards.py                   # Tes regresi guard RAG & normalisasi
├── vectorstore/                             # Indeks Hybrid FAISS + BM25 (142 chunk)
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
2. **Pasang bobot model hasil Colab V12** *(bobot `.safetensors` tidak disertakan di GitHub karena melebihi batas 100 MB)*:
   - Latih via `notebooks/finetuning_indoT5_UINSAGPT_v12.ipynb` di Google Colab (GPU T4/A100) lalu ekstrak `uinsagpt_model_v12.zip` ke `models/uinsagpt_model/`.
   - *(Opsional)* Tanpa bobot pun aplikasi tetap bisa dibuka dalam **Mock Mode**.
3. **Bangun ulang indeks RAG (bila dokumen `data/raw/` diubah):**
   ```powershell
   python -m src.build_index
   ```
4. **Jalankan uji regresi & evaluasi:**
   ```powershell
   python tests/test_rag_guards.py
   python -m src.evaluate --mock --max-samples 20
   ```
5. **Jalankan aplikasi Streamlit:**
   ```powershell
   streamlit run app.py
   ```
