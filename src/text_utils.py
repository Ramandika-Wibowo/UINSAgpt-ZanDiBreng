"""Utilitas pembersihan teks, normalisasi istilah UINSA, dan chunking dokumen."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

NO_INFO_RESPONSE = "Informasi tidak tersedia pada dokumen referensi UINSA."

# Pemetaan singkatan resmi & istilah umum di lingkungan UINSA Surabaya.
# Format: singkatan -> nama lengkap kanonik.
UINSA_ABBREVIATIONS: dict[str, str] = {
    "UINSA": "Universitas Islam Negeri Sunan Ampel Surabaya",
    "IAIN": "Institut Agama Islam Negeri",
    "FUF": "Fakultas Ushuluddin dan Filsafat",
    "FTIK": "Fakultas Tarbiyah dan Ilmu Keguruan",
    "FSH": "Fakultas Syariah dan Hukum",
    "FEBI": "Fakultas Ekonomi dan Bisnis Islam",
    "FDK": "Fakultas Dakwah dan Komunikasi",
    "FST": "Fakultas Sains dan Teknologi",
    "FPK": "Fakultas Psikologi dan Kesehatan",
    "FISIP": "Fakultas Ilmu Sosial dan Ilmu Politik",
    "FAH": "Fakultas Adab dan Humaniora",
    "FK": "Fakultas Kedokteran",
    "SIAKAD": "Sistem Informasi Akademik",
    "SPAN-PTKIN": "Seleksi Prestasi Akademik Nasional Perguruan Tinggi Keagamaan Islam Negeri",
    "UM-PTKIN": "Ujian Masuk Perguruan Tinggi Keagamaan Islam Negeri",
    "SNBP": "Seleksi Nasional Berdasarkan Prestasi",
    "SNBT": "Seleksi Nasional Berdasarkan Tes",
    "KIP": "Kartu Indonesia Pintar",
    "LP2M": "Lembaga Penelitian dan Pengabdian kepada Masyarakat",
    "LPM": "Lembaga Penjaminan Mutu",
    "P2B": "Pusat Pengembangan Bahasa",
    "ULT": "Unit Layanan Terpadu",
    "KRS": "Kartu Rencana Studi",
    "KHS": "Kartu Hasil Studi",
    "KKN": "Kuliah Kerja Nyata",
    "UKT": "Uang Kuliah Tunggal",
    "PAI": "Pendidikan Agama Islam",
    "PBA": "Pendidikan Bahasa Arab",
    "PBI": "Pendidikan Bahasa Inggris",
    "MPI": "Manajemen Pendidikan Islam",
    "PGMI": "Pendidikan Guru Madrasah Ibtidaiyah",
    "PIAUD": "Pendidikan Islam Anak Usia Dini",
    "HKI": "Hukum Keluarga Islam",
    "HES": "Hukum Ekonomi Syariah",
    "HPI": "Hukum Pidana Islam",
    "KPI": "Komunikasi dan Penyiaran Islam",
    "BKI": "Bimbingan dan Konseling Islam",
    "PMI": "Pengembangan Masyarakat Islam",
    "IAT": "Ilmu Al-Qur'an dan Tafsir",
    "AFI": "Aqidah dan Filsafat Islam",
    "BSA": "Bahasa dan Sastra Arab",
    "SPI": "Sejarah Peradaban Islam",
    "Mazawa": "Manajemen Zakat dan Wakaf",
}

# Variasi penulisan lokasi kampus & nama institusi menuju bentuk seragam.
_CAMPUS_VARIANT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bKampus\s+(?:1\s+)?A\.?\s*Yani\b", re.IGNORECASE), "Kampus 1 Ahmad Yani"),
    (re.compile(r"\bKampus\s+Ayani\b", re.IGNORECASE), "Kampus 1 Ahmad Yani"),
    (re.compile(r"\b(?:Jl\.|Jalan)\s*A\.?\s*Yani\b", re.IGNORECASE), "Jl. Ahmad Yani"),
    (re.compile(r"\bA\.?\s*Yani\b", re.IGNORECASE), "Ahmad Yani"),
    (re.compile(r"\bKampus\s+(?:2\s+)?Gn\.?\s*Anyar\b", re.IGNORECASE), "Kampus 2 Gunung Anyar"),
    (re.compile(r"\bGn\.?\s*Anyar\b", re.IGNORECASE), "Gunung Anyar"),
    (re.compile(r"\bUIN\s+Sunan\s+Ampel(?:\s+Surabaya)?\b", re.IGNORECASE), "UINSA"),
]

# Stopword minimal bahasa Indonesia untuk meningkatkan presisi pencocokan leksikal BM25.
_INDONESIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "yang",
        "dan",
        "di",
        "ke",
        "dari",
        "pada",
        "untuk",
        "dengan",
        "atau",
        "adalah",
        "ialah",
        "ini",
        "itu",
        "tersebut",
        "dalam",
        "sebagai",
        "oleh",
        "apa",
        "apakah",
        "saja",
        "mana",
        "dimana",
        "bagaimana",
        "kapan",
        "siapa",
        "berapa",
        "juga",
        "serta",
        "antara",
        "lain",
        "meliputi",
        "mencakup",
        "ada",
        "memiliki",
        "menjadi",
        "tolong",
        "sebutkan",
        "jelaskan",
    }
)

# Istilah institusi umum yang tidak perlu diekspansi ke banyak kata di BM25 agar skor kata kunci spesifik tetap dominan.
_BM25_SKIP_EXPAND: frozenset[str] = frozenset({"UINSA", "IAIN", "SPAN-PTKIN", "UM-PTKIN"})

# Peta terbalik (nama lengkap lowercase -> singkatan) untuk ekspansi dua arah.
_FULLNAME_TO_ABBR: dict[str, str] = {
    full.lower(): abbr for abbr, full in UINSA_ABBREVIATIONS.items()
}

# Regex gabungan untuk singkatan (case-sensitive untuk menghindari ambigu huruf biasa)
# dan nama lengkap (case-insensitive), diurutkan dari string terpanjang.
_ABBR_PATTERN = re.compile(
    r"\b("
    + "|".join(
        re.escape(abbr)
        for abbr in sorted(UINSA_ABBREVIATIONS.keys(), key=len, reverse=True)
    )
    + r")\b"
)
_FULLNAME_PATTERN = re.compile(
    r"\b("
    + "|".join(
        re.escape(full)
        for full in sorted(UINSA_ABBREVIATIONS.values(), key=len, reverse=True)
    )
    + r")\b",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Membersihkan karakter tidak valid, spasi berlebih, dan artefak ekstraksi PDF."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    # Gabungkan kata yang terpotong tanda hubung di pergantian baris PDF.
    normalized = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Hilangkan karakter kontrol selain newline dan tab.
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", normalized)

    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(cleaned_lines)
    # Batasi baris kosong berturut-turut maksimal satu jeda paragraf.
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def normalize_uinsa_terms(
    text: str,
    mode: Literal["expand", "canonical"] = "expand",
) -> str:
    """Menormalisasi singkatan dan istilah kampus UINSA.

    Args:
        text: Teks masukan.
        mode:
            - "expand": Menambahkan padanan singkatan/nama lengkap agar pencarian
              FAISS dan BM25 menangkap kedua bentuk secara akurat.
            - "canonical": Mengganti singkatan langsung menjadi bentuk lengkap.
    """
    if not text:
        return ""

    result = text
    for pattern, replacement in _CAMPUS_VARIANT_PATTERNS:
        result = pattern.sub(replacement, result)

    if mode == "canonical":
        return _ABBR_PATTERN.sub(
            lambda m: UINSA_ABBREVIATIONS.get(m.group(1), m.group(1)),
            result,
        )

    # Mode "expand": ekspansi dua arah tanpa duplikasi jika padanan sudah tertulis di dekatnya.
    def _expand_abbr(match: re.Match[str]) -> str:
        abbr = match.group(1)
        full = UINSA_ABBREVIATIONS[abbr]
        window_start = max(0, match.start() - len(full) - 8)
        window_end = min(len(result), match.end() + len(full) + 8)
        nearby = result[window_start:window_end].lower()
        if full.lower() in nearby:
            return abbr
        return f"{abbr} ({full})"

    result = _ABBR_PATTERN.sub(_expand_abbr, result)

    def _expand_fullname(match: re.Match[str]) -> str:
        matched_text = match.group(1)
        abbr = _FULLNAME_TO_ABBR[matched_text.lower()]
        window_start = max(0, match.start() - len(abbr) - 8)
        window_end = min(len(result), match.end() + len(abbr) + 8)
        nearby = result[window_start:window_end]
        if re.search(rf"\b{re.escape(abbr)}\b", nearby):
            return matched_text
        return f"{matched_text} ({abbr})"

    result = _FULLNAME_PATTERN.sub(_expand_fullname, result)

    # Pastikan istilah lokasi kampus saling terhubung antara Ahmad Yani / Gunung Anyar dan kode kampusnya.
    if "ahmad yani" in result.lower() and "kampus 1" not in result.lower():
        result = re.sub(
            r"\bAhmad Yani\b",
            "Kampus 1 Ahmad Yani",
            result,
            count=1,
            flags=re.IGNORECASE,
        )
    if "gunung anyar" in result.lower() and "kampus 2" not in result.lower():
        result = re.sub(
            r"\bGunung Anyar\b",
            "Kampus 2 Gunung Anyar",
            result,
            count=1,
            flags=re.IGNORECASE,
        )

    return re.sub(r"[ \t]+", " ", result).strip()


def tokenize_for_bm25(text: str, remove_stopwords: bool = True) -> list[str]:
    """Menormalisasi dan melakukan tokenisasi teks untuk pencarian leksikal BM25."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    # Samakan variasi penulisan kampus & nama universitas sebelum ekspansi selektif
    result = cleaned
    for pattern, replacement in _CAMPUS_VARIANT_PATTERNS:
        result = pattern.sub(replacement, result)
    result = re.sub(
        r"\bUniversitas\s+Islam\s+Negeri\s+Sunan\s+Ampel(?:\s+Surabaya)?\b",
        "UINSA",
        result,
        flags=re.IGNORECASE,
    )

    # Ekspansi dua arah singkatan fakultas/prodi/unit, lewati istilah institusi panjang agar IDF tetap tajam
    def _expand_selective(match: re.Match[str]) -> str:
        abbr = match.group(1)
        if abbr in _BM25_SKIP_EXPAND:
            return abbr
        return f"{abbr} {UINSA_ABBREVIATIONS[abbr]}"

    def _expand_fullname_selective(match: re.Match[str]) -> str:
        matched_text = match.group(1)
        abbr = _FULLNAME_TO_ABBR[matched_text.lower()]
        if abbr in _BM25_SKIP_EXPAND:
            return matched_text
        return f"{matched_text} {abbr}"

    expanded = _ABBR_PATTERN.sub(_expand_selective, result)
    expanded = _FULLNAME_PATTERN.sub(_expand_fullname_selective, expanded).lower()
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", expanded)
    if not remove_stopwords:
        return tokens
    return [tok for tok in tokens if tok not in _INDONESIAN_STOPWORDS]


def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> list[str]:
    """Memecah teks menjadi potongan berbasis jumlah kata dengan overlap.

    Struktur paragraf dan baris baru dipertahankan di dalam tiap chunk agar
    keterbacaan konteks di UI dan ekstraksi kalimat tetap rapi.

    Args:
        text: Teks sumber.
        chunk_size: Target jumlah kata per chunk (default 250 kata).
        overlap: Jumlah kata tumpang tindih antar chunk berurutan (default 50 kata).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size harus lebih besar dari 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap harus berada pada rentang [0, chunk_size - 1].")

    cleaned = clean_text(text)
    word_matches = list(re.finditer(r"\S+", cleaned))
    if not word_matches:
        return []
    if len(word_matches) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    total_words = len(word_matches)
    while start < total_words:
        end = min(start + chunk_size, total_words)
        char_start = word_matches[start].start()
        char_end = word_matches[end - 1].end()
        chunks.append(cleaned[char_start:char_end].strip())
        if end == total_words:
            break
        start += step
    return chunks


def format_indot5_prompt(question: str, context: str) -> str:
    """Membentuk format prompt standar untuk training dan inferensi IndoT5-base."""
    return f"jawab pertanyaan berdasarkan konteks: {question.strip()} konteks: {context.strip()}"


def _read_txt_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _read_pdf_file(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "Paket 'pypdf' dibutuhkan untuk membaca file PDF. "
            "Jalankan 'pip install pypdf' atau gunakan file .txt."
        ) from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def load_documents_from_dir(raw_dir: str | Path) -> list[dict[str, str]]:
    """Membaca seluruh file .txt dan .pdf dari direktori data/raw."""
    directory = Path(raw_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Direktori dokumen tidak ditemukan: {directory}")

    documents: list[dict[str, str]] = []
    files = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".pdf"}
    )

    for file_path in files:
        if file_path.suffix.lower() == ".txt":
            raw_content = _read_txt_file(file_path)
        else:
            raw_content = _read_pdf_file(file_path)

        cleaned = clean_text(raw_content)
        if not cleaned:
            logger.warning("Melewati file kosong: %s", file_path.name)
            continue

        documents.append(
            {
                "source": file_path.name,
                "path": str(file_path),
                "text": cleaned,
            }
        )

    return documents
