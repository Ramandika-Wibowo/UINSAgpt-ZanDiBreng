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
    "FTK": "Fakultas Tarbiyah dan Keguruan",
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
    "PMB": "Penerimaan Mahasiswa Baru",
    "PPID": "Pejabat Pengelola Informasi dan Dokumentasi",
    "PUSBIS": "Pusat Pengembangan Bisnis",
    "Digilib": "Digital Library Perpustakaan Digital",
    "UKM": "Unit Kegiatan Mahasiswa",
    "UKK": "Unit Kegiatan Khusus",
    "UPTQ": "Unit Pengembangan Tahfidzul Qur'an",
    "IQMA": "Ikatan Qori' Qori'ah Mahasiswa",
    "UKPI": "Unit Kegiatan Pengembangan Intelektual",
    "PSM": "Paduan Suara Mahasiswa",
    "UKOR": "Unit Kegiatan Olahraga",
    "Menwa": "Resimen Mahasiswa",
    "CBT": "Computer Based Test",
    "UTBK": "Ujian Tulis Berbasis Komputer",
    "PSDAL": "Pengelolaan Sumberdaya Alam dan Lingkungan",
    "PPG": "Pendidikan Profesi Guru",
    "HTN": "Hukum Tata Negara",
    "MD": "Manajemen Dakwah",
    "EPIT": "TOEFL UINSA",
    "ALaT": "TOAFL Umum",
    "BJS": "Bank Jatim Syariah",
    "BSI": "Bank Syariah Indonesia",
    "BTN": "Bank Tabungan Negara",
    "SEMA": "Senat Mahasiswa",
    "DEMA": "Dewan Eksekutif Mahasiswa",
    "HMJ": "Himpunan Mahasiswa Jurusan",
    "HMPS": "Himpunan Mahasiswa Program Studi",
    "PBAK": "Pengenalan Budaya Akademik dan Kemahasiswaan",
    "UPZ": "Unit Pengumpul Zakat",
    "VA": "Virtual Account",
    "IPI": "Iuran Pengembangan Institusi",
    "PUSTIPD": "Pusat Sistem Teknologi Informasi dan Pangkalan Data",
    "AAKK": "Administrasi Akademik Kemahasiswaan dan Kerja Sama",
    "AUPK": "Administrasi Umum Perencanaan dan Keuangan",
    "Kaprodi": "Ketua Program Studi",
    "Sekprodi": "Sekretaris Program Studi",
    "Kalab": "Kepala Laboratorium",
    "SKEK": "Satuan Kredit Ekstrakurikuler",
    "SKPI": "Surat Keterangan Pendamping Ijazah",
    "BIB": "Beasiswa Indonesia Bangkit",
    "KTM": "Kartu Tanda Mahasiswa",
    "MBKM": "Merdeka Belajar Kampus Merdeka",
    "OBE": "Outcome-Based Education",
    "PPKS": "Pencegahan dan Penanganan Kekerasan Seksual",
    "GenBI": "Generasi Baru Indonesia Bank Indonesia",
    "BCB": "Beasiswa Cendekia BAZNAS",
}

# Variasi penulisan lokasi kampus, sinonim istilah tanya, & nama institusi menuju bentuk seragam.
_CAMPUS_VARIANT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bKampus\s+(?:1\s+)?A\.?\s*Yani\b", re.IGNORECASE), "Kampus 1 Ahmad Yani"),
    (re.compile(r"\bKampus\s+Ayani\b", re.IGNORECASE), "Kampus 1 Ahmad Yani"),
    (re.compile(r"\b(?:Jl\.|Jalan)\s*A\.?\s*Yani\b", re.IGNORECASE), "Jl. Ahmad Yani"),
    (re.compile(r"\bA\.?\s*Yani\b", re.IGNORECASE), "Ahmad Yani"),
    (re.compile(r"\bKampus\s+(?:2\s+)?Gn\.?\s*Anyar\b", re.IGNORECASE), "Kampus 2 Gunung Anyar"),
    (re.compile(r"\bGn\.?\s*Anyar\b", re.IGNORECASE), "Gunung Anyar"),
    (re.compile(r"\bUIN\s+Sunan\s+Ampel(?:\s+Surabaya)?\b", re.IGNORECASE), "UINSA"),
    (re.compile(r"\b(?:WR|Wakil\s+Rektor)\s*(?:1|I)\b", re.IGNORECASE), "Wakil Rektor I"),
    (re.compile(r"\b(?:WR|Wakil\s+Rektor)\s*(?:2|II)\b", re.IGNORECASE), "Wakil Rektor II"),
    (re.compile(r"\b(?:WR|Wakil\s+Rektor)\s*(?:3|III)\b", re.IGNORECASE), "Wakil Rektor III"),
    (re.compile(r"\bwadek\b", re.IGNORECASE), "Wakil Dekan"),
    (re.compile(r"\bsekretaris\s+(?:prodi|jurusan)\b", re.IGNORECASE), "Sekprodi"),
    (re.compile(r"\b(?:ketua|kepala)\s+lab(?:oratorium)?\b", re.IGNORECASE), "Kepala Laboratorium Kalab"),
    (re.compile(r"\b(?:almamater|riwayat\s+pendidikan)\b", re.IGNORECASE), "riwayat pendidikan lulusan"),
    (re.compile(r"\bsyari['’]ah\b", re.IGNORECASE), "syariah"),
    (re.compile(r"\b(?:lupa\s+)?(?:kata\s+sandi|reset\s+akun|reset\s+password|lupa\s+password)\b", re.IGNORECASE), "reset kata sandi lupa password akun PUSTIPD helpdesk"),
    (
        re.compile(
            r"\b(?:beridi\w*|berdiri\w*|didirikan|terbentuk\w*|tanggal\s+lahir\w*|tahun\s+lahir\w*|"
            r"hari\s+lahir\w*|ulang\s+tahun)\b",
            re.IGNORECASE,
        ),
        "berdiri sejarah tahun berdiri tanggal lahir dies natalis",
    ),
    (re.compile(r"\b(?:prodi|jurusan)\b", re.IGNORECASE), "program studi"),
    (re.compile(r"\b(?:alamat|alamatnya|lokasi|lokasinya|letak)\b", re.IGNORECASE), "alamat beralamat lokasi"),
    (re.compile(r"\bbayar\b", re.IGNORECASE), "pembayaran bayar"),
    (re.compile(r"\bdata\s+sains\b", re.IGNORECASE), "Sains Data"),
    (re.compile(r"\b(?:fakultas\s+)?saintek\b", re.IGNORECASE), "FST Fakultas Sains dan Teknologi"),
    (re.compile(r"\bsisfo\b", re.IGNORECASE), "Sistem Informasi"),
    (re.compile(r"\bilkom\b", re.IGNORECASE), "Ilmu Komunikasi"),
    (re.compile(r"\b(?:daftar\s+kuliah|pendaftaran\s+mahasiswa|masuk\s+uinsa|daftar\s+uinsa)\b", re.IGNORECASE), "pendaftaran PMB jalur masuk"),
    (re.compile(r"\b(?:biaya\s+kuliah|uang\s+kuliah)\b", re.IGNORECASE), "UKT Uang Kuliah Tunggal biaya"),
    (re.compile(r"(?<!fakultas\s)\bsains\s+dan\s+teknologi\b", re.IGNORECASE), "Fakultas Sains dan Teknologi"),
    (re.compile(r"(?<!fakultas\s)\bsyariah\s+dan\s+hukum\b", re.IGNORECASE), "Fakultas Syariah dan Hukum"),
    (re.compile(r"(?<!fakultas\s)\bekonomi\s+dan\s+bisnis\s+islam\b", re.IGNORECASE), "Fakultas Ekonomi dan Bisnis Islam"),
    (re.compile(r"(?<!fakultas\s)\btarbiyah\s+dan\s+(?:ilmu\s+)?keguruan\b", re.IGNORECASE), "Fakultas Tarbiyah dan Keguruan"),
    (re.compile(r"(?<!fakultas\s)\bushuluddin\s+dan\s+filsafat\b", re.IGNORECASE), "Fakultas Ushuluddin dan Filsafat"),
    (re.compile(r"(?<!fakultas\s)\bdakwah\s+dan\s+komunikasi\b", re.IGNORECASE), "Fakultas Dakwah dan Komunikasi"),
    (re.compile(r"(?<!fakultas\s)\badab\s+dan\s+humaniora\b", re.IGNORECASE), "Fakultas Adab dan Humaniora"),
    (re.compile(r"(?<!fakultas\s)\bpsikologi\s+dan\s+kesehatan\b", re.IGNORECASE), "Fakultas Psikologi dan Kesehatan"),
    (re.compile(r"(?<!fakultas\s)\bilmu\s+sosial\s+dan\s+ilmu\s+politik\b", re.IGNORECASE), "Fakultas Ilmu Sosial dan Ilmu Politik"),
    (re.compile(r"\bmahad\b", re.IGNORECASE), "Ma'had"),
    (re.compile(r"\bFAHUM\b", re.IGNORECASE), "FAHUM FAH"),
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
        "gimana",
        "gmn",
        "bagaimanakah",
        "dimanakah",
        "siapakah",
        "berapakah",
        "yg",
        "dgn",
        "utk",
        "gak",
        "ga",
        "nggak",
        "dong",
        "sih",
        "nih",
        "ya",
        "mau",
        "tanya",
        "info",
        "infonya",
        "kasih",
        "tau",
        "tahu",
        "bisa",
        "saya",
        "aku",
        "cara",
    }
)

# Istilah institusi umum yang tidak perlu diekspansi ke banyak kata di BM25 agar skor kata kunci spesifik tetap dominan.
_BM25_SKIP_EXPAND: frozenset[str] = frozenset({"UINSA", "IAIN", "SPAN-PTKIN", "UM-PTKIN"})

# Singkatan yang wajib case-sensitive karena bertabrakan dengan kata bahasa Indonesia biasa ('alat').
_CASE_SENSITIVE_ABBRS: frozenset[str] = frozenset({"ALaT"})
_ABBR_LOWER_MAP: dict[str, tuple[str, str]] = {
    abbr.lower(): (abbr, full)
    for abbr, full in UINSA_ABBREVIATIONS.items()
    if abbr not in _CASE_SENSITIVE_ABBRS
}

# Peta terbalik (nama lengkap lowercase -> singkatan) untuk ekspansi dua arah.
_FULLNAME_TO_ABBR: dict[str, str] = {
    full.lower(): abbr for abbr, full in UINSA_ABBREVIATIONS.items()
}

# Regex singkatan (case-insensitive kecuali _CASE_SENSITIVE_ABBRS) dan nama lengkap, diurutkan dari terpanjang.
_ABBR_PATTERN = re.compile(
    r"\b("
    + "|".join(
        re.escape(abbr)
        for abbr in sorted(UINSA_ABBREVIATIONS.keys(), key=len, reverse=True)
    )
    + r")\b",
    re.IGNORECASE,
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
        def _to_canonical(match: re.Match[str]) -> str:
            raw = match.group(1)
            if raw in _CASE_SENSITIVE_ABBRS:
                return UINSA_ABBREVIATIONS[raw]
            mapped = _ABBR_LOWER_MAP.get(raw.lower())
            return mapped[1] if mapped else raw

        return _ABBR_PATTERN.sub(_to_canonical, result)

    # Mode "expand": ekspansi dua arah tanpa duplikasi jika padanan sudah tertulis di dekatnya.
    def _expand_abbr(match: re.Match[str]) -> str:
        raw = match.group(1)
        if raw in _CASE_SENSITIVE_ABBRS:
            abbr, full = raw, UINSA_ABBREVIATIONS[raw]
        elif raw.lower() in _ABBR_LOWER_MAP:
            abbr, full = _ABBR_LOWER_MAP[raw.lower()]
        else:
            return raw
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
        raw = match.group(1)
        if raw in _CASE_SENSITIVE_ABBRS:
            abbr, full = raw, UINSA_ABBREVIATIONS[raw]
        elif raw.lower() in _ABBR_LOWER_MAP:
            abbr, full = _ABBR_LOWER_MAP[raw.lower()]
        else:
            return raw
        if abbr in _BM25_SKIP_EXPAND:
            return abbr
        return f"{abbr} {full}"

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
    """Memecah teks menjadi potongan berbasis jumlah kata dengan overlap yang sadar paragraf.

    Algoritma mengelompokkan paragraf utuh hingga mendekati `chunk_size` (~250 kata)
    agar judul bagian/fakultas tidak terpotong di tengah kalimat, sambil mempertahankan
    tumpang tindih sekitar `overlap` (~50 kata) antar potongan berurutan.

    Args:
        text: Teks sumber.
        chunk_size: Target jumlah kata per chunk (default 250 kata).
        overlap: Target jumlah kata tumpang tindih antar chunk berurutan (default 50 kata).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size harus lebih besar dari 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap harus berada pada rentang [0, chunk_size - 1].")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    total_words = len(cleaned.split())
    if total_words <= chunk_size:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    if len(paragraphs) <= 1:
        # Fallback sliding window untuk teks tanpa pemisah paragraf
        word_matches = list(re.finditer(r"\S+", cleaned))
        chunks: list[str] = []
        step = chunk_size - overlap
        start = 0
        n_words = len(word_matches)
        while start < n_words:
            end = min(start + chunk_size, n_words)
            chunks.append(cleaned[word_matches[start].start() : word_matches[end - 1].end()].strip())
            if end == n_words:
                break
            start += step
        return chunks

    # Mode sadar-seksi bernomor (mis. "1. Fakultas...", "2. Sejarah..."):
    # Setiap seksi utuh dipertahankan sebagai chunk fokus agar tidak mencampur topik/fakultas.
    section_re = re.compile(r"^\d+\.\s+\S")
    numbered_indices = [i for i, p in enumerate(paragraphs) if section_re.match(p)]
    if len(numbered_indices) >= 2:
        sections: list[str] = []
        intro_paras: list[str] = []
        cur_sec: list[str] = []
        for idx, para in enumerate(paragraphs):
            if idx < numbered_indices[0]:
                # Lewati baris judul kapital semua yang sangat pendek (< 18 kata)
                if len(para.split()) >= 18:
                    intro_paras.append(para)
                continue
            if section_re.match(para):
                if cur_sec:
                    sections.append("\n\n".join(cur_sec))
                cur_sec = [para]
            else:
                cur_sec.append(para)
        if cur_sec:
            sections.append("\n\n".join(cur_sec))

        raw_sections = (["\n\n".join(intro_paras)] if intro_paras else []) + sections
        section_chunks: list[str] = []
        for sec in raw_sections:
            if len(sec.split()) <= chunk_size:
                section_chunks.append(sec)
            else:
                word_matches = list(re.finditer(r"\S+", sec))
                step = chunk_size - overlap
                start = 0
                while start < len(word_matches):
                    end = min(start + chunk_size, len(word_matches))
                    section_chunks.append(
                        sec[word_matches[start].start() : word_matches[end - 1].end()].strip()
                    )
                    if end == len(word_matches):
                        break
                    start += step
        if section_chunks:
            return section_chunks

    chunks = []
    current_paras: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = len(para.split())

        # Jika satu paragraf sangat panjang (> chunk_size), pecah secara terpisah
        if para_words > chunk_size:
            if current_paras:
                chunks.append("\n\n".join(current_paras))
                current_paras = []
                current_words = 0
            word_matches = list(re.finditer(r"\S+", para))
            step = chunk_size - overlap
            start = 0
            while start < len(word_matches):
                end = min(start + chunk_size, len(word_matches))
                chunks.append(para[word_matches[start].start() : word_matches[end - 1].end()].strip())
                if end == len(word_matches):
                    break
                start += step
            continue

        if current_paras and (current_words + para_words > chunk_size):
            chunks.append("\n\n".join(current_paras))

            # Ambil paragraf penutup sebagai overlap (~overlap kata) bila memungkinkan
            overlap_paras: list[str] = []
            overlap_words = 0
            for prev_p in reversed(current_paras):
                w = len(prev_p.split())
                if overlap_paras and overlap_words + w > overlap + 40:
                    break
                overlap_paras.insert(0, prev_p)
                overlap_words += w
                if overlap_words >= overlap:
                    break

            # Pastikan paragraf baru tidak membuat chunk overlap melebihi batas keras
            while overlap_paras and (overlap_words + para_words > chunk_size):
                removed = overlap_paras.pop(0)
                overlap_words -= len(removed.split())

            current_paras = overlap_paras + [para]
            current_words = overlap_words + para_words
        else:
            current_paras.append(para)
            current_words += para_words

    if current_paras:
        chunks.append("\n\n".join(current_paras))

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
