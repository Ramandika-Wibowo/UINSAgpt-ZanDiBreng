"""Engine inferensi UinsaGPT: Hybrid RAG (FAISS + BM25 RRF) & Fine-Tuned IndoT5-base."""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.text_utils import (
    NO_INFO_RESPONSE,
    chunk_text,
    clean_text,
    format_indot5_prompt,
    load_documents_from_dir,
    normalize_uinsa_terms,
    tokenize_for_bm25,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "uinsagpt_model"
DEFAULT_VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_MODEL_URL = (
    "https://github.com/Ramandika-Wibowo/UINSAgpt-ZanDiBreng/"
    "releases/download/v14-model/uinsagpt_model_v14.zip"
)
_MODEL_ALLOWED_EXTS = {".json", ".safetensors", ".bin", ".model", ".txt", ".spm"}


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _extract_model_zip(zip_path: Path, target_dir: Path) -> Path:
    """Mengekstrak file model dari arsip ZIP secara aman (tahan Zip-Slip & mendukung zip datar/bersarang)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Path arsip tidak aman: {info.filename}")
            fname = member_path.name
            if not fname or fname.startswith(".") or Path(fname).suffix.lower() not in _MODEL_ALLOWED_EXTS:
                continue
            dest = (target_dir / fname).resolve()
            if dest.parent != target_resolved:
                raise ValueError(f"Target ekstraksi di luar direktori model: {fname}")
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted += 1
    if extracted == 0 or not _has_finetuned_model(target_dir):
        raise ValueError("Arsip ZIP tidak berisi config.json dan bobot model IndoT5 yang valid.")
    return target_dir


def _is_cloud_mount() -> bool:
    return str(PROJECT_ROOT).startswith("/mount/src")


def _cloud_cache_dir() -> Path:
    """Direktori cache berbasis disk (hindari /mount/src & hindari /tmp tmpfs berbasis RAM di container Linux)."""
    home_cache = Path.home() / ".cache" / "uinsagpt_model_v14"
    if _is_writable_dir(home_cache):
        return home_cache
    return Path(tempfile.gettempdir()) / "uinsagpt_model_v14"


def _download_model_zip(url: str, preferred_dir: Path) -> Path:
    """Mengunduh dan mengekstrak bobot model ZIP dari URL HTTPS (mis. GitHub Release) ke direktori tulis-aman."""
    if not url.startswith("https://"):
        raise ValueError("URL unduhan model wajib menggunakan protokol HTTPS.")
    # Di Streamlit Cloud (/mount/src), selalu simpan di ~/.cache agar tidak memicu file-watcher atau memakan RAM tmpfs
    cache_dir = _cloud_cache_dir() if _is_cloud_mount() else (
        preferred_dir if _is_writable_dir(preferred_dir) else _cloud_cache_dir()
    )
    if _has_finetuned_model(cache_dir):
        return cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_zip = cache_dir / "_download_model.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "UinsaGPT/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_zip.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        return _extract_model_zip(tmp_zip, cache_dir)
    finally:
        tmp_zip.unlink(missing_ok=True)


def _has_finetuned_model(model_dir: Path) -> bool:
    """Memeriksa apakah direktori model berisi config.json dan file bobot IndoT5."""
    if not model_dir.exists() or not model_dir.is_dir():
        return False
    if not (model_dir / "config.json").is_file():
        return False

    weight_patterns = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    if any((model_dir / fname).is_file() for fname in weight_patterns):
        return True

    return any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))


_GREETING_RE = re.compile(
    r"^(?:halo|hai|hello|hi|assalamu'?alaikum|salam|selamat\s+(?:pagi|siang|sore|malam)|permisi|p)\b[\s!.,?]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^(?:terima\s*kasih|makasih|thanks|thank\s+you|syukron|oke\s+makasih|ok\s+terima\s*kasih)\b[\s!.,?]*$",
    re.IGNORECASE,
)
_IDENTITY_RE = re.compile(
    r"^(?:siapa\s+kamu|kamu\s+siapa|kamu\s+bisa\s+apa|apa\s+itu\s+uinsagpt|perkenalkan\s+dirimu)\b[\s!.,?]*$",
    re.IGNORECASE,
)


def _handle_chitchat(question: str) -> str | None:
    """Menangani sapaan, ucapan terima kasih, dan pertanyaan identitas secara natural."""
    q = question.strip()
    if _GREETING_RE.match(q):
        return (
            "Halo! Saya **UinsaGPT**, asisten informasi Universitas Islam Negeri Sunan Ampel (UINSA) Surabaya. "
            "Saya siap membantu menjawab pertanyaan seputar pimpinan & profil UINSA, alamat Kampus 1 Ahmad Yani "
            "dan Kampus 2 Gunung Anyar, daftar fakultas & program studi, jalur PMB, sistem UKT, beasiswa, "
            "layanan digital (MyUINSA/SIAKAD/Digilib/Tarisa), P2B, perpustakaan, fasilitas kampus, Ma'had, serta UKM/UKK. "
            "Ada yang ingin Anda tanyakan?"
        )
    if _THANKS_RE.match(q):
        return "Sama-sama! Silakan tanyakan lagi kapan saja jika ada informasi lain seputar UINSA Surabaya yang ingin Anda ketahui."
    if _IDENTITY_RE.match(q):
        return (
            "Saya **UinsaGPT**, chatbot tanya-jawab berbasis **Fine-Tuned IndoT5-base** dan **Hybrid RAG (FAISS + BM25)** "
            "yang dirancang khusus untuk membantu menjawab informasi resmi seputar **UINSA Surabaya** secara akurat "
            "berdasarkan dokumen referensi."
        )
    return None


_FOLLOWUP_PREFIX_RE = re.compile(
    r"^(?:kalau|kalo|lalu|terus|trus|bagaimana\s+dengan|gimana\s+dengan|nah\s+kalau)\b",
    re.IGNORECASE,
)
_STANDALONE_INTENT_RE = re.compile(
    r"\b(?:dekan|dekanat|kaprodi|ketua\s+pro(?:gram\s+)?studi|sekprodi|sekretaris\s+pro(?:di|gram\s+studi)|"
    r"kalab|ketua\s+lab(?:oratorium)?|kepala\s+lab(?:oratorium)?|lulusan|almamater|riwayat\s+pendidikan|"
    r"spesialisasi|keahlian|dosen|guru\s+besar|profesor|prodi|program\s+studi|jurusan|sejarah|"
    r"berdiri\w*|beridi\w*|tanggal\s+lahir|alamat|lokasi|letak|biaya|ukt|tarif|beasiswa|cuti|syarat|"
    r"kontak|jalur|pmb|daftar|wisuda|skripsi|rektor|wakil\s+rektor|fasilitas|akreditasi|visi|misi|"
    r"perpustakaan|digilib|siakad|tarisa)\b",
    re.IGNORECASE,
)
_BARE_PRONOUN_FOLLOWUP_RE = re.compile(
    r"\b(?:di\s+sana|di\s+situ|tersebut|alamatnya|prodinya|lokasinya|biayanya|syaratnya|"
    r"kontaknya|dekannya|kaprodinya|jadwalnya|linknya|caranya)\b",
    re.IGNORECASE,
)


def _has_anchor_entity(text: str) -> bool:
    return any(pat.search(text) for pat, _ in _ANCHOR_ENTITY_GROUPS)


def _replace_anchor_entity(text: str, replacement: str) -> str:
    for pat, _ in _ANCHOR_ENTITY_GROUPS:
        if pat.search(text):
            return re.sub(r"\s+", " ", pat.sub(replacement, text, count=1)).strip()
    return f"{text.rstrip('?.! ')} {replacement}".strip()


def _enrich_followup_query(
    question: str,
    chat_history: list[dict[str, Any]] | None,
) -> str:
    """Hanya memperkaya pertanyaan yang benar-benar merujuk konteks sebelumnya (anaforis/lanjutan eksplisit)."""
    if not chat_history:
        return question

    is_bare_pronoun = bool(_BARE_PRONOUN_FOLLOWUP_RE.search(question)) and not _has_anchor_entity(question)
    words = question.split()
    is_short_continuation = (
        bool(_FOLLOWUP_PREFIX_RE.search(question))
        and len(words) <= 4
        and not _STANDALONE_INTENT_RE.search(question)
    )
    if not (is_bare_pronoun or is_short_continuation):
        return question

    prev_user_msgs = [
        m.get("content", "").strip()
        for m in chat_history
        if m.get("role") == "user" and m.get("content", "").strip() != question.strip()
    ]
    if not prev_user_msgs:
        return question

    last_user_q = prev_user_msgs[-1]
    if _handle_chitchat(last_user_q) is not None:
        return question
    # Untuk lanjutan seperti "kalau FEBI?" setelah "Siapa dekan FST?", ganti entitas lama di tempatnya
    if is_short_continuation and _has_anchor_entity(question):
        tail = _FOLLOWUP_PREFIX_RE.sub("", question).strip(" ?.!")
        return _replace_anchor_entity(last_user_q, tail) if tail else question
    return f"{last_user_q.rstrip('?.! ')} {question}"


def _clean_generated_answer(text: str) -> str:
    """Merapikan artefak spasi dan tanda baca hasil decode tokenizer IndoT5."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return NO_INFO_RESPONSE

    # Perbaiki spasi di sekitar tanda kurung akibat perilaku tokenizer IndoT5, mis. 'Teknologi( FST)'
    cleaned = re.sub(r"([A-Za-z0-9])\s*\(\s*([^()]+?)\s*\)", r"\1 (\2)", cleaned)
    # Hapus tanda baca berulang seperti ',,,,,,' atau '((('
    cleaned = re.sub(r"([,;:])(?:\s*\1)+", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\(", "(", cleaned)
    # Hapus spasi sebelum tanda baca akhir/pemisah dan rapikan spasi setelahnya (jaga https://)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;])([^\s\d.,;:!?)\"'])", r"\1 \2", cleaned)
    cleaned = re.sub(r":(?!//)([^\s\d.,;:!?)\"'])", r": \1", cleaned)
    # Bersihkan sisa karakter pembuka/penutup rusak di tepi string & seimbangkan kurung tutup yang terpotong
    cleaned = cleaned.lstrip(" ,;:-.")
    cleaned = re.sub(r"[\s,;:\-(]+$", "", cleaned).strip()
    open_p, close_p = cleaned.count("("), cleaned.count(")")
    if open_p > close_p:
        cleaned = cleaned.rstrip(".") + (")" * (open_p - close_p)) + ("." if cleaned.endswith(".") else "")

    if not cleaned:
        return NO_INFO_RESPONSE
    if cleaned.rstrip(". ").lower() == NO_INFO_RESPONSE.rstrip(". ").lower():
        return NO_INFO_RESPONSE
    return cleaned


_MONETARY_Q_RE = re.compile(
    r"\b(?:tarif|nominal|rupiah|biaya\s+(?:formulir|kuliah\s+ukt)|harga|denda|uang\s+saku|"
    r"sewa\s+(?:kamar|asrama)|menginap\s+per\s+malam|golongan\s+\d+)\b",
    re.IGNORECASE,
)
_CURRENCY_CTX_RE = re.compile(r"\b(?:rp\.?\s*\d|rupiah|\d+[.,]\d{3})\b", re.IGNORECASE)
_EXTERNAL_CAMPUS_RE = re.compile(
    r"\b(?:its|unair|unesa|ugm|itb|unpad|undip|ipb|unbraw|airlangga|brawijaya|"
    r"sepuluh\s+nopember|gadjah\s+mada|diponegoro|universitas\s+(?:indonesia|negeri\s+surabaya)|"
    r"uin\s+(?:malang|jakarta|jogja|yogyakarta|bandung|walisongo|maulana\s+malik))\b",
    re.IGNORECASE,
)
_PRIVATE_OR_UNPUBLISHED_RE = re.compile(
    r"(?:\b(?:wa|whatsapp|hp|telepon|telp|email|rekening|alamat\s+rumah|tanggal\s+lahir)\s+pribadi\b|"
    r"\b(?:gaji\s+pokok|tunjangan\s+sertifikasi|npwp|ktp|password\s+wi-?fi)\b|"
    r"\bsiapa\s+(?:presiden|wakil\s+presiden|gubernur|bupati|walikota|wali\s+kota)\b)",
    re.IGNORECASE,
)

# Istilah atribut spesifik yang bila ditanyakan WAJIB muncul eksplisit di dalam konteks referensi
_REQUIRED_ATTRIBUTE_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\bdekan\b", re.IGNORECASE), ("dekan",)),
    (re.compile(r"\bdekanat\b", re.IGNORECASE), ("dekanat",)),
    (re.compile(r"\b(?:kaprodi|ketua\s+pro(?:gram\s+)?studi)\b", re.IGNORECASE), ("kaprodi", "ketua program studi")),
    (
        re.compile(r"\b(?:sekprodi|sekretaris\s+pro(?:di|gram\s+studi)|sekretaris\s+jurusan)\b", re.IGNORECASE),
        ("sekprodi", "sekretaris prodi", "sekretaris program studi"),
    ),
    (
        re.compile(
            r"\b(?:tanggal\s+lahir|tahun\s+lahir|hari\s+lahir|dies\s+natalis|"
            r"kapan\s+ber(?:diri|idi)\w*|tahun\s+ber(?:diri|idi)\w*)\b",
            re.IGNORECASE,
        ),
        ("berdiri", "didirikan", "tanggal lahir", "hari lahir", "dies natalis", "diluncurkan", "dibuka"),
    ),
    (re.compile(r"\bdirektur\s+pascasarjana\b", re.IGNORECASE), ("direktur",)),
    (re.compile(r"\bkepala\s+perpustakaan\b", re.IGNORECASE), ("kepala perpustakaan",)),
    (
        re.compile(r"\b(?:kalab|ketua\s+lab(?:oratorium)?|kepala\s+lab(?:oratorium)?)\b", re.IGNORECASE),
        ("kepala laboratorium", "kalab"),
    ),
    (
        re.compile(r"\b(?:riwayat\s+pendidikan|almamater|kuliah\s+(?:s1|s2|s3|di\s+mana)|pendidikannya)\b", re.IGNORECASE),
        ("riwayat pendidikan",),
    ),
    (
        re.compile(r"\b(?:spesialisasi|bidang\s+keahlian|keahlian\s+dosen|keahliannya)\b", re.IGNORECASE),
        ("spesialisasi keilmuan", "spesialisasi"),
    ),
    (re.compile(r"\btoefl\b", re.IGNORECASE), ("toefl", "epit")),
    (re.compile(r"\btoafl\b", re.IGNORECASE), ("toafl", "alat")),
    (re.compile(r"\bskor\s+minimal\b", re.IGNORECASE), ("skor minimal",)),
    (re.compile(r"\bpassing\s+grade\b", re.IGNORECASE), ("passing grade",)),
    (re.compile(r"\bkuota\b", re.IGNORECASE), ("kuota",)),
    (re.compile(r"\bdaya\s+tampung\b", re.IGNORECASE), ("daya tampung", "kuota")),
    (re.compile(r"\bpengumuman\b", re.IGNORECASE), ("pengumuman",)),
    (re.compile(r"\bwisuda\b", re.IGNORECASE), ("wisuda",)),
    (
        re.compile(r"\bgelar\b", re.IGNORECASE),
        ("gelar", "bergelar"),
    ),
    (re.compile(r"\bprofil\s+lulusan\b", re.IGNORECASE), ("profil lulusan", "ulul albab", "smart, pious")),
    (re.compile(r"\bpassword\b", re.IGNORECASE), ("password",)),
    (re.compile(r"\bjam\s+(?:buka|tutup|operasional|layanan)\b", re.IGNORECASE), ("jam", "pukul", "buka", "wib")),
    (re.compile(r"\bjadwal\s+pertandingan\b", re.IGNORECASE), ("pertandingan",)),
    (re.compile(r"\btiket\s+(?:pesawat|kereta)\b", re.IGNORECASE), ("tiket",)),
)

# Entitas jangkar: jika ditanyakan eksplisit, minimal salah satu padanannya wajib ada di konteks
_ANCHOR_ENTITY_GROUPS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\bdigilib\b", re.IGNORECASE), ("digilib", "perpustakaan digital")),
    (re.compile(r"\bmyuinsa\b", re.IGNORECASE), ("myuinsa", "my.uinsa.ac.id")),
    (re.compile(r"\bsinau\b", re.IGNORECASE), ("sinau", "e-learning")),
    (re.compile(r"\bsiakad\b", re.IGNORECASE), ("siakad", "sistem informasi akademik")),
    (re.compile(r"\bskek\b", re.IGNORECASE), ("skek", "satuan kredit ekstrakurikuler")),
    (re.compile(r"\bskpi\b", re.IGNORECASE), ("skpi", "surat keterangan pendamping ijazah")),
    (re.compile(r"\bpustipd\b", re.IGNORECASE), ("pustipd", "pusat sistem teknologi informasi")),
    (re.compile(r"\btarisa\b", re.IGNORECASE), ("tarisa", "tarisa.uinsa.ac.id")),
    (re.compile(r"\b(?:ukt|uang\s+kuliah\s+tunggal)\b", re.IGNORECASE), ("ukt", "uang kuliah tunggal", "tarisa")),
    (re.compile(r"\bppid\b", re.IGNORECASE), ("ppid",)),
    (re.compile(r"\bgreensa\b", re.IGNORECASE), ("greensa",)),
    (re.compile(r"\bulul\s+albab\b", re.IGNORECASE), ("ulul albab",)),
    (re.compile(r"\bklinik\s+pratama\b", re.IGNORECASE), ("klinik pratama",)),
    (re.compile(r"\b(?:p2b|pusat\s+pengembangan\s+bahasa)\b", re.IGNORECASE), ("p2b", "pusat pengembangan bahasa")),
    (re.compile(r"\bepit\b", re.IGNORECASE), ("epit", "toefl")),
    (re.compile(r"\bALaT\b"), ("alat", "toafl")),
    (re.compile(r"\bpsdal\b", re.IGNORECASE), ("psdal", "pengelolaan sumberdaya alam")),
    (re.compile(r"\bma'?had\b", re.IGNORECASE), ("ma'had", "mahad", "berasrama")),
    (re.compile(r"\bupz\b", re.IGNORECASE), ("upz", "unit pengumpul zakat")),
    (re.compile(r"\bpbak\b", re.IGNORECASE), ("pbak", "pengenalan budaya akademik")),
    (re.compile(r"\blp2m\b", re.IGNORECASE), ("lp2m", "penelitian dan pengabdian")),
    (re.compile(r"\bwakil\s+rektor\b", re.IGNORECASE), ("wakil rektor",)),
    (re.compile(r"\b(?:fst|saintek|fakultas\s+sains\s+dan\s+teknologi)\b", re.IGNORECASE), ("fst", "sains dan teknologi", "saintek")),
    (re.compile(r"\b(?:febi|fakultas\s+ekonomi\s+dan\s+bisnis\s+islam)\b", re.IGNORECASE), ("febi", "ekonomi dan bisnis islam")),
    (re.compile(r"\b(?:fk|fakultas\s+kedokteran)\b", re.IGNORECASE), ("fk", "kedokteran")),
    (re.compile(r"\b(?:fpk|fakultas\s+psikologi\s+dan\s+kesehatan)\b", re.IGNORECASE), ("fpk", "psikologi dan kesehatan")),
    (re.compile(r"\b(?:fisip|fakultas\s+ilmu\s+sosial\s+dan\s+ilmu\s+politik)\b", re.IGNORECASE), ("fisip", "ilmu sosial dan ilmu politik")),
    (re.compile(r"\b(?:fah|fahum|fakultas\s+adab\s+dan\s+humaniora)\b", re.IGNORECASE), ("fah", "fahum", "adab dan humaniora")),
    (re.compile(r"\b(?:fsh|fakultas\s+syariah\s+dan\s+hukum)\b", re.IGNORECASE), ("fsh", "syariah dan hukum")),
    (re.compile(r"\b(?:ftik|ftk|fakultas\s+tarbiyah)\b", re.IGNORECASE), ("ftik", "ftk", "tarbiyah")),
    (re.compile(r"\b(?:fuf|fakultas\s+ushuluddin)\b", re.IGNORECASE), ("fuf", "ushuluddin")),
    (re.compile(r"\b(?:fdk|fakultas\s+dakwah)\b", re.IGNORECASE), ("fdk", "dakwah dan komunikasi")),
)


_UPPERCASE_ACRONYMS_RE = re.compile(
    r"\b(uinsa|fst|fsh|febi|fuf|ftk|ftik|fdk|fpk|fisip|fah|fahum|fk|ukt|pmb|siakad|ppid|"
    r"lp2m|lpm|p2b|pustipd|skek|skpi|bib|ktm|ult|aakk|aupk|pusbis|kip|ipi|spi|psdal|epit|pbak|ukm|ukk|ppg|s1|s2|s3)\b",
    re.IGNORECASE,
)
_QWORD_RE = re.compile(
    r"\b(?:siapa|siapakah|apa|apakah|dimana|di\s+mana|dimanakah|bagaimana|bagaimanakah|"
    r"gimana|kapan|berapa|berapakah|mengapa|kenapa|sebutkan|jelaskan)\b",
    re.IGNORECASE,
)


_PERSON_EDU_Q_RE = re.compile(
    r"(?:\b(?:riwayat\s+pendidikan|almamater|kuliah\s+(?:s1|s2|s3|di\s+mana))\b|"
    r"\blulusan\b(?!\s+(?:prodi|program\s+studi|fakultas|uinsa|sma|smk|ma|s1|s2|s3|fst|fsh|febi|ftk|ftik|fuf|fdk|fpk|fisip|fahum|fah|fk)\b))",
    re.IGNORECASE,
)
_PERSON_SPEC_Q_RE = re.compile(
    r"\b(?:spesialisasi|bidang\s+keahlian|keahlian\s+dosen|keahliannya)\b",
    re.IGNORECASE,
)
_NON_PERSON_EDU_PREFIX_RE = re.compile(
    r"\b(?:gelar|profil|syarat|prospek|karier|karir|akreditasi|biaya|ukt|beasiswa)\b",
    re.IGNORECASE,
)


def _is_person_education_query(question: str) -> bool:
    """Mendeteksi kueri riwayat pendidikan/almamater dosen spesifik (mis. 'lulusan bayu adhi nugroho')."""
    if _NON_PERSON_EDU_PREFIX_RE.search(question):
        return False
    if re.search(r"\b(?:riwayat\s+pendidikan|almamater|kuliah\s+(?:s1|s2|s3|di\s+mana))\b", question, re.IGNORECASE):
        return True
    if not _PERSON_EDU_Q_RE.search(question):
        return False
    # Pastikan ada token nama orang (bukan sekadar nama prodi/fakultas umum)
    q_toks = set(tokenize_for_bm25(question))
    person_toks = {
        t for t in q_toks
        if not t.isdigit()
        and t not in _ROLE_OR_PREFIX_TOKENS
        and t not in _GENERIC_Q_TOKENS
        and t not in {"lulusan", "almamater", "riwayat", "pendidikan", "mana", "universitas", "kampus", "kuliah", "sistem", "informasi", "lingkungan", "sipil", "arsitektur", "biologi", "matematika", "kelautan", "gizi", "psikologi", "sosiologi", "politik", "komunikasi", "akuntansi", "kedokteran"}
    }
    return bool(person_toks)


def _normalize_question_for_generation(question: str) -> str:
    """Menyeragamkan singkatan informal & kueri kata kunci singkat agar selaras dengan pola prompt IndoT5."""
    q = question.strip()
    q = re.sub(r"\b(?:wr|wakil\s+rektor)\s*(?:1|i)\b", "Wakil Rektor I", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(?:wr|wakil\s+rektor)\s*(?:2|ii)\b", "Wakil Rektor II", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(?:wr|wakil\s+rektor)\s*(?:3|iii)\b", "Wakil Rektor III", q, flags=re.IGNORECASE)
    q = re.sub(r"^(?:kalau|kalo|lalu|terus|trus)\s+", "", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(?:ketua|kepala)\s+lab(?:oratorium)?\b|\bkalab\b", "Kepala Laboratorium", q, flags=re.IGNORECASE)
    q = re.sub(r"\bketua\s+(pustipd|p2b|spi|biro(?:\s+(?:aakk|aupk))?|perpustakaan)\b", r"Kepala \1", q, flags=re.IGNORECASE)
    q = re.sub(r"\bketua\s+(?:pusat\s+)?ma'?had\b", "Kepala Pusat Ma'had Al-Jami'ah", q, flags=re.IGNORECASE)
    q = re.sub(r"\bdata\s+sains\b", "Sains Data", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(?:fakultas\s+)?saintek\b", "Fakultas Sains dan Teknologi (FST)", q, flags=re.IGNORECASE)
    q = re.sub(r"\bsisfo\b", "Sistem Informasi", q, flags=re.IGNORECASE)
    q = re.sub(r"\bilkom\b", "Ilmu Komunikasi", q, flags=re.IGNORECASE)
    q = re.sub(r"\bberidi(nya)?\b", r"berdiri\1", q, flags=re.IGNORECASE)
    q = re.sub(r"\bbiaya\s+kuliah\b", "biaya UKT", q, flags=re.IGNORECASE)
    q = re.sub(r"\bgimana\b", "Bagaimana", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(?:daftar\s+kuliah|masuk\s+uinsa)\b", "jalur pendaftaran PMB UINSA", q, flags=re.IGNORECASE)
    # Selaraskan kueri daftar jamak 'siapa saja dosen <prodi>' agar memakai template daftar dosen lengkap
    q = re.sub(
        r"\bsiapa\s+saja\s+dosen\s+(?!prodi\b|program\s+studi\b|fakultas\b|tetap\b)",
        "Siapa saja daftar dosen Prodi ",
        q,
        flags=re.IGNORECASE,
    )
    q = _UPPERCASE_ACRONYMS_RE.sub(lambda m: m.group(1).upper(), q)

    # Kueri pendek 'lulusan <nama dosen>' diubah menjadi pertanyaan riwayat pendidikan eksplisit
    if _is_person_education_query(q) and not _QWORD_RE.search(q):
        q = f"Bagaimana riwayat pendidikan (lulusan) {re.sub(r'^lulusan\s+', '', q, flags=re.IGNORECASE)}?"
        return q.strip()

    # Ubah kueri kata kunci singkat tanpa kata tanya (mis. 'kaprodi Sains Data', 'wisuda UINSA') menjadi kalimat tanya
    if not _QWORD_RE.search(q):
        if re.match(
            r"^(?:kaprodi|sekprodi|sekretaris\s+pro(?:di|gram\s+studi)|dekan|dekanat|rektor|"
            r"wakil\s+rektor|wakil\s+dekan|wadek|direktur|kepala|ketua|kalab|dosen|guru\s+besar|profesor)\b",
            q,
            re.IGNORECASE,
        ):
            q = f"Siapa {q}?"
        elif re.match(r"^(?:tanggal\s+lahir|tahun\s+berdiri|hari\s+lahir|dies\s+natalis|sejarah)\b", q, re.IGNORECASE):
            q = f"Kapan tahun berdiri dan {q}?"
        elif re.match(r"^(?:prodi|program\s+studi|jurusan)\b", q, re.IGNORECASE):
            q = f"Apa saja {q}?"
        elif re.match(r"^(?:alamat|lokasi|letak)\b", q, re.IGNORECASE):
            q = f"Dimana {q}?"
        elif re.match(r"^(?:cara|prosedur|alur)\b", q, re.IGNORECASE):
            q = f"Bagaimana {q}?"
        elif re.match(r"^(?:biaya|ukt|tarif|masa\s+studi|kuota)\b", q, re.IGNORECASE):
            q = f"Berapa {q}?"
        elif len(q.split()) <= 4:
            q = f"Apa informasi dan ketentuan mengenai {q}?"
    return q.strip() or question.strip()


_ROLE_OR_PREFIX_TOKENS: frozenset[str] = frozenset(
    {
        "kaprodi", "ketua", "sekprodi", "sekretaris", "program", "studi", "prodi", "jurusan",
        "dosen", "pengajar", "tetap", "daftar", "fakultas", "uinsa", "surabaya", "s1", "s2", "s3",
        "magister", "doktor", "fst", "fsh", "febi", "ftk", "ftik", "fuf", "fdk", "fpk", "fisip",
        "fahum", "fah", "fk", "sains", "teknologi", "teknik", "ilmu", "pendidikan", "hukum",
        "manajemen", "sastra", "islam", "syariah", "ekonomi", "gelar", "lulusan", "profil",
        "akreditasi", "peringkat", "status", "prospek", "karier", "karir",
    }
)
# Kata umum/waktu/kasual yang tidak cukup menjadi satu-satunya kecocokan konten untuk pertanyaan luar domain
_GENERIC_Q_TOKENS: frozenset[str] = frozenset(
    {
        "tahun", "periode", "sekarang", "terbaru", "nomor", "nama", "berapa", "siapa",
        "kapan", "dimana", "lokasi", "letak", "alamat", "beralamat", "daftar", "pendaftaran",
        "masuk", "kuliah", "biaya", "cara", "info", "gimana", "ketentuan", "mengenai",
    }
)


def _is_grounded_in_context(
    question: str,
    context_text: str,
    source_chunks: list[str] | None = None,
) -> bool:
    """Memverifikasi apakah entitas & atribut yang ditanyakan benar-benar didukung oleh konteks."""
    ctx_lower = context_text.lower()

    # 0. Tolak kueri kampus lain, data privat/PII, pejabat publik non-UINSA, dan nominal golongan UKT non-FK yang tidak dipublikasikan
    if _EXTERNAL_CAMPUS_RE.search(question) and not re.search(r"\b(?:uinsa|sunan\s+ampel)\b", question, re.IGNORECASE):
        return False
    if _PRIVATE_OR_UNPUBLISHED_RE.search(question):
        return False
    m_gol = re.search(r"\b(?:ukt|kelompok|golongan)\s+([2-8])\b", question, re.IGNORECASE)
    if (
        m_gol
        and not re.search(r"\b(?:kedokteran|fk)\b", question, re.IGNORECASE)
        and not re.search(rf"\b(?:ukt|kelompok|golongan)\s+{m_gol.group(1)}\b", ctx_lower)
    ):
        return False

    # 1. Pertanyaan menanyakan nominal/tarif/harga spesifik namun konteks (atau chunk entitas terkait)
    #    tidak memuat angka mata uang
    if _MONETARY_Q_RE.search(question):
        if not _CURRENCY_CTX_RE.search(context_text):
            return False
        if source_chunks:
            matched_ent_chunks = []
            for ent_pat, synonyms in _ANCHOR_ENTITY_GROUPS:
                if ent_pat.search(question):
                    matched_ent_chunks.extend(
                        ch for ch in source_chunks if any(s in ch.lower() for s in synonyms)
                    )
            if matched_ent_chunks and not any(_CURRENCY_CTX_RE.search(ch) for ch in matched_ent_chunks):
                return False

    # 2. Pertanyaan menanyakan atribut/jabatan spesifik yang tidak tercantum pada konteks
    for pat, required_terms in _REQUIRED_ATTRIBUTE_PATTERNS:
        if pat.search(question) and not any(term in ctx_lower for term in required_terms):
            return False

    # 2a. Kueri Kepala Laboratorium (Kalab / Ketua Lab) untuk fakultas spesifik: wajib ada baris '- Kepala Laboratorium <Fakultas>' yang cocok
    if re.search(r"\b(?:kalab|ketua\s+lab(?:oratorium)?|kepala\s+lab(?:oratorium)?)\b", question, re.IGNORECASE):
        kalab_lines = [ln.lower() for ln in context_text.splitlines() if ln.strip().startswith("-") and "kepala laboratorium" in ln.lower()]
        if kalab_lines:
            q_fac_toks = {
                t for t in tokenize_for_bm25(question)
                if not t.isdigit()
                and t not in _GENERIC_Q_TOKENS
                and t not in {"kalab", "kepala", "ketua", "lab", "laboratorium", "fakultas", "uinsa", "surabaya", "periode", "daftar", "lengkap", "seluruh", "semua", "nama"}
            }
            if q_fac_toks and not any(
                any(re.search(rf"\b{re.escape(t)}\b", ln) for t in q_fac_toks)
                for ln in kalab_lines
            ):
                return False

    # 2b. Kueri riwayat pendidikan/almamater atau spesialisasi dosen spesifik: wajib ada atribut & nama dosen pada baris profil yang sama
    if _is_person_education_query(question) or _PERSON_SPEC_Q_RE.search(question):
        req_kw = "riwayat pendidikan" if _is_person_education_query(question) else "spesialisasi keilmuan"
        if req_kw not in ctx_lower:
            return False
        q_name_toks = {
            t for t in tokenize_for_bm25(question)
            if not t.isdigit()
            and t not in _ROLE_OR_PREFIX_TOKENS
            and t not in _GENERIC_Q_TOKENS
            and t not in {"lulusan", "almamater", "riwayat", "pendidikan", "spesialisasi", "keilmuan", "keahlian", "bidang", "mana", "universitas", "kampus", "kuliah", "bagaimana", "dr", "prof", "ir", "hj", "h"}
        }
        if q_name_toks:
            matching_lines = [
                ln.lower() for ln in context_text.splitlines()
                if req_kw in ln.lower()
            ]
            if not any(
                sum(1 for t in q_name_toks if re.search(rf"\b{re.escape(t)}\b", ln)) >= max(1, len(q_name_toks) - 1)
                for ln in matching_lines
            ):
                return False

    # 3. Entitas jangkar yang ditanyakan eksplisit wajib hadir pada konteks
    for ent_pat, synonyms in _ANCHOR_ENTITY_GROUPS:
        if ent_pat.search(question):
            if not any(syn in ctx_lower for syn in synonyms):
                return False

    # 4. Jika menanyakan Kaprodi/Sekprodi/Dosen/Gelar/Profil Lulusan/Akreditasi dari prodi spesifik (mis. 'teknik elektro'),
    #    kata pembeda nama prodinya wajib muncul di konteks agar prodi fiktif langsung ditolak.
    if re.search(
        r"\b(?:kaprodi|ketua\s+pro(?:gram\s+)?studi|sekprodi|sekretaris\s+pro(?:di|gram\s+studi)|"
        r"dosen\s+pro(?:di|gram\s+studi)|gelar(?:\s+lulusan)?|profil\s+lulusan|akreditasi)\b",
        question,
        re.IGNORECASE,
    ):
        q_all = set(tokenize_for_bm25(question))
        distinctive_prodi = {
            t for t in q_all if not t.isdigit() and t not in _GENERIC_Q_TOKENS and t not in _ROLE_OR_PREFIX_TOKENS
        }
        if "sistem" not in question.lower():
            distinctive_prodi.discard("informasi")
        c_all = set(tokenize_for_bm25(context_text))
        if distinctive_prodi and not (distinctive_prodi <= c_all):
            return False

    # 5. Pastikan ada irisan token konten non-angka & non-umum antara pertanyaan dan konteks
    q_toks = set(tokenize_for_bm25(question))
    c_toks = set(tokenize_for_bm25(context_text))
    if q_toks and not (q_toks & c_toks):
        return False
    specific_q_toks = {t for t in q_toks if not t.isdigit() and t not in _GENERIC_Q_TOKENS}
    if specific_q_toks:
        matched_specific = specific_q_toks & c_toks
        if not matched_specific:
            return False
        # Tolak pertanyaan luar domain (tanpa menyebut UINSA) yang hanya cocok kebetulan pada <50% kata kunci
        if (
            len(specific_q_toks) >= 3
            and "uinsa" not in q_toks
            and len(matched_specific) / len(specific_q_toks) < 0.5
        ):
            return False

    return True


def _ensure_lecturer_profile_attribute(
    question: str,
    focused_context: str,
    answer: str,
) -> str:
    """Jika kueri menanyakan Riwayat Pendidikan / Spesialisasi dosen tetapi jawaban IndoT5
    terhenti pada jabatan/prodi dan melewatkan atribut target, lengkapi langsung dari baris profil resmi.
    """
    is_edu = _is_person_education_query(question)
    is_spec = bool(_PERSON_SPEC_Q_RE.search(question))
    if not (is_edu or is_spec):
        return answer
    attr_label = "Riwayat Pendidikan (Lulusan)" if is_edu else "Spesialisasi Keilmuan"
    bullet = next(
        (ln.strip() for ln in focused_context.splitlines() if ln.strip().startswith("- ") and attr_label in ln),
        None,
    )
    if not bullet:
        return answer
    m = re.match(r"^-\s*([^(]+?)\s*\(([^)]+)\)\s*-\s*(.+?)\.?$", bullet)
    if not m:
        return answer
    nama, meta, body = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
    m_val = (
        re.search(r"Riwayat Pendidikan \(Lulusan\):\s*(.+?)(?:;\s*Spesialisasi Keilmuan:|$)", body)
        if is_edu
        else re.search(r"Spesialisasi Keilmuan:\s*(.+)$", body)
    )
    if not m_val:
        return answer
    val = m_val.group(1).strip(" ;.")
    meta_toks = set(tokenize_for_bm25(meta)) | {"surabaya", "uinsa", "prodi", "program", "studi", "fakultas", "dosen"}
    val_toks = {t for t in tokenize_for_bm25(val) if len(t) >= 3 and t not in meta_toks}
    ans_toks = set(tokenize_for_bm25(answer))
    if val_toks and (len(val_toks & ans_toks) / len(val_toks)) >= 0.5:
        return answer
    if is_edu:
        return f"Berdasarkan profil resmi dosen UINSA Surabaya ({meta}), riwayat pendidikan (lulusan) **{nama}** adalah: {val}."
    return f"Berdasarkan profil resmi dosen UINSA Surabaya ({meta}), spesialisasi keilmuan **{nama}** adalah: {val}."


def _verify_generated_answer(question: str, context_text: str, answer: str) -> str:
    """Menyaring jawaban yang sekadar mengulang pertanyaan (echo) atau mengarang nominal rupiah."""
    if not answer or answer == NO_INFO_RESPONSE:
        return NO_INFO_RESPONSE

    low = answer.lower().strip()
    # Echo prompt/pertanyaan
    if low.startswith(("konteks:", "pertanyaan:")) or answer.endswith("?"):
        return NO_INFO_RESPONSE

    q_toks = set(re.findall(r"[a-z0-9]+", question.lower()))
    a_toks = set(re.findall(r"[a-z0-9]+", low))
    if q_toks and a_toks:
        jaccard = len(q_toks & a_toks) / len(q_toks | a_toks)
        if jaccard >= 0.85:
            return NO_INFO_RESPONSE

    # Tolak angka nominal rupiah karangan yang tidak muncul di konteks referensi
    if _CURRENCY_CTX_RE.search(answer) and not _CURRENCY_CTX_RE.search(context_text):
        return NO_INFO_RESPONSE

    return answer


_LECTURER_Q_RE = re.compile(
    r"\b(?:dosen|pengajar|guru\s+besar|profesor|prof\.?|nip|mengajar)\b",
    re.IGNORECASE,
)


def _wrap_focused_lines(lines: list[str], first_idx: int, kept_lines: list[str]) -> str:
    """Membungkus baris bullet terpilih dengan judul seksi & header (Unit:; Topik:) terdekat."""
    header = next(
        (lines[j] for j in range(first_idx - 1, -1, -1) if re.match(r"^\d+\.\s+", lines[j])),
        lines[0] if not lines[0].startswith(("-", "*")) else "",
    )
    unit_line = next(
        (lines[j] for j in range(first_idx - 1, -1, -1) if lines[j].startswith("(Unit:")),
        "",
    )
    return "\n".join(p for p in (header, unit_line, *kept_lines) if p)


def _focus_context_for_query(question: str, context_text: str) -> str:
    """Menyaring baris bullet tidak relevan pada daftar panjang agar atensi IndoT5 tepat ke entitas target."""
    lines = [ln.strip() for ln in context_text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return context_text

    # 1. Pertanyaan spesifik 1 Kaprodi atau 1 Sekprodi pada chunk daftar panjang
    if re.search(
        r"\b(?:kaprodi|ketua\s+pro(?:gram\s+)?studi|sekprodi|sekretaris\s+pro(?:di|gram\s+studi))\b",
        question,
        re.IGNORECASE,
    ):
        bullets = [
            (idx_ln, ln)
            for idx_ln, ln in enumerate(lines)
            if ln.startswith(("-", "*")) and ("kaprodi:" in ln.lower() or "sekprodi:" in ln.lower())
        ]
        if len(bullets) >= 3:
            q_toks = set(tokenize_for_bm25(question)) - {
                "kaprodi", "ketua", "sekprodi", "sekretaris", "program", "studi", "fakultas",
                "sains", "teknologi", "fst", "fsh", "febi", "ftk", "ftik", "fuf", "fdk",
                "fpk", "fisip", "fahum", "fah", "uinsa", "s1", "s2", "s3", "siapa",
            }
            if "data" in question.lower():
                q_toks.update({"sains", "data"})
            if q_toks:
                best_hits, best_idx, best_bullet = max(
                    ((len(q_toks & set(tokenize_for_bm25(ln))), idx_ln, ln) for idx_ln, ln in bullets),
                    key=lambda x: x[0],
                )
                if best_hits >= 1:
                    return _wrap_focused_lines(lines, best_idx, ["- " + best_bullet.lstrip("-* ").strip()])

    # 2. Pertanyaan nominal/UKT khusus Fakultas Kedokteran di antara beberapa bullet UKT umum
    if re.search(r"\b(?:kedokteran|fk)\b", question, re.IGNORECASE) and re.search(
        r"\b(?:biaya|ukt|tarif|nominal)\b", question, re.IGNORECASE
    ):
        fk_bullets = []
        for ln in lines:
            if ln.startswith("-") and re.search(r"\b(?:kedokteran|fk)\b", ln, re.IGNORECASE):
                fk_sents = [
                    s.strip()
                    for s in re.split(r"(?<=\.)\s+", ln.lstrip("- ").strip())
                    if re.search(r"\b(?:kedokteran|fk)\b", s, re.IGNORECASE)
                ]
                fk_bullets.append("- " + " ".join(fk_sents) if fk_sents else ln)
        if fk_bullets:
            header = lines[0] if not lines[0].startswith("-") else ""
            unit_line = next((ln for ln in lines[:3] if ln.startswith("(Unit:")), "")
            return "\n".join(p for p in (header, unit_line, *fk_bullets) if p)

    # 3. Pertanyaan gelar / profil lulusan untuk 1 prodi spesifik pada daftar prodi FST
    if re.search(r"\b(?:gelar|profil\s+lulusan)\b", question, re.IGNORECASE) and not (
        len(lines) >= 2 and "Topik: Profil_Lulusan" in lines[1]
    ):
        deg_bullets = [(idx_ln, ln) for idx_ln, ln in enumerate(lines) if ln.startswith("-") and "gelar:" in ln.lower()]
        if len(deg_bullets) >= 2:
            q_toks = set(tokenize_for_bm25(question)) - {
                "gelar", "profil", "lulusan", "prodi", "program", "studi", "fakultas",
                "sains", "teknologi", "saintek", "fst", "uinsa", "s1", "s2", "s3", "apa",
                "ketentuan", "mengenai",
            }
            if "sistem" not in question.lower():
                q_toks.discard("informasi")
            if q_toks:
                best_hits, best_idx, best_bullet = max(
                    ((len(q_toks & set(tokenize_for_bm25(ln))), idx_ln, ln) for idx_ln, ln in deg_bullets),
                    key=lambda x: x[0],
                )
                if best_hits >= 1:
                    return _wrap_focused_lines(lines, best_idx, [best_bullet])

    # 4. Pertanyaan Kepala Laboratorium (Kalab / Ketua Lab) untuk 1 fakultas spesifik
    if re.search(r"\b(?:kalab|ketua\s+lab(?:oratorium)?|kepala\s+lab(?:oratorium)?)\b", question, re.IGNORECASE):
        kalab_bullets = [(idx_ln, ln) for idx_ln, ln in enumerate(lines) if ln.startswith("-") and "kepala laboratorium" in ln.lower()]
        if len(kalab_bullets) >= 2:
            q_toks = set(tokenize_for_bm25(question)) - {
                "kalab", "kepala", "ketua", "lab", "laboratorium", "fakultas", "uinsa", "surabaya", "siapa",
            }
            if q_toks:
                best_hits, best_idx, best_bullet = max(
                    ((len(q_toks & set(tokenize_for_bm25(ln))), idx_ln, ln) for idx_ln, ln in kalab_bullets),
                    key=lambda x: x[0],
                )
                if best_hits >= 1:
                    return _wrap_focused_lines(lines, best_idx, [best_bullet])

    # 5. Pertanyaan Riwayat Pendidikan (Lulusan) atau Spesialisasi Keilmuan 1 dosen spesifik pada Topik: Profil_Dosen
    if _is_person_education_query(question) or _PERSON_SPEC_Q_RE.search(question):
        prof_bullets = [
            (idx_ln, ln)
            for idx_ln, ln in enumerate(lines)
            if ln.startswith("-") and ("riwayat pendidikan" in ln.lower() or "spesialisasi keilmuan" in ln.lower())
        ]
        if len(prof_bullets) >= 2:
            q_toks = set(tokenize_for_bm25(question)) - {
                "lulusan", "almamater", "riwayat", "pendidikan", "spesialisasi", "keilmuan",
                "keahlian", "bidang", "dosen", "uinsa", "surabaya", "bagaimana", "apa", "siapa",
            }
            if q_toks:
                best_hits, best_idx, best_bullet = max(
                    ((len(q_toks & set(tokenize_for_bm25(ln.split(" - ", 1)[0]))), idx_ln, ln) for idx_ln, ln in prof_bullets),
                    key=lambda x: x[0],
                )
                if best_hits >= 1:
                    return _wrap_focused_lines(lines, best_idx, [best_bullet])

    # 6. Pertanyaan Akreditasi untuk 1 prodi spesifik pada daftar prodi (Topik: Akreditasi)
    if re.search(r"\b(?:akreditasi|terakreditasi)\b", question, re.IGNORECASE) and not re.search(
        r"\b(?:daftar|semua|seluruh|institusi|kampus\s+uinsa|universitas)\b", question, re.IGNORECASE
    ):
        acc_bullets = [(idx_ln, ln) for idx_ln, ln in enumerate(lines) if ln.startswith("-") and " - akreditasi:" in ln.lower()]
        if len(acc_bullets) >= 2:
            q_toks = set(tokenize_for_bm25(question)) - {
                "akreditasi", "terakreditasi", "status", "peringkat", "prodi", "program",
                "studi", "jurusan", "fakultas", "uinsa", "surabaya", "s1", "s2", "s3",
                "apa", "berapa", "bagaimana", "ban", "pt", "lam", "sk", "nomor", "masa", "berlaku",
            }
            if "sistem" not in question.lower():
                q_toks.discard("informasi")
            if q_toks:
                scored_acc = [
                    (len(q_toks & set(tokenize_for_bm25(ln.split(" - Akreditasi:", 1)[0]))), idx_ln, ln)
                    for idx_ln, ln in acc_bullets
                ]
                best_hits = max(s[0] for s in scored_acc)
                if best_hits >= (2 if len(q_toks) >= 2 else 1):
                    matched = [(idx_ln, ln) for hits, idx_ln, ln in scored_acc if hits == best_hits]
                    return _wrap_focused_lines(lines, matched[0][0], [ln for _, ln in matched])

    # 7. Pertanyaan pimpinan unit/UPT/biro/lembaga spesifik (mis. Kepala PUSTIPD, P2B, LPM, LP2M, SPI, Biro)
    if re.search(r"\b(?:ketua|kepala|pimpinan)\b", question, re.IGNORECASE) and re.search(
        r"\b(?:pustipd|p2b|ma'?had|mahad|perpustakaan|io|international\s+office|lpm|lp2m|lppm|spi|biro|aakk|aupk|pusbis)\b",
        question,
        re.IGNORECASE,
    ):
        unit_bullets = [(idx_ln, ln) for idx_ln, ln in enumerate(lines) if ln.startswith("-") and ":" in ln]
        if len(unit_bullets) >= 2:
            q_toks = set(tokenize_for_bm25(question)) - {
                "ketua", "kepala", "pimpinan", "siapa", "uinsa", "surabaya", "pusat", "unit", "lembaga", "biro",
            }
            if q_toks:
                best_hits, best_idx, best_bullet = max(
                    ((len(q_toks & set(tokenize_for_bm25(ln))), idx_ln, ln) for idx_ln, ln in unit_bullets),
                    key=lambda x: x[0],
                )
                if best_hits >= 1:
                    return _wrap_focused_lines(lines, best_idx, [best_bullet])

    return context_text


def _format_complete_structured_list(
    question: str,
    sources: list[dict[str, Any]],
) -> str | None:
    """Memastikan jawaban daftar panjang (dosen prodi, 9 kalab, prodi fakultas) tampil 100% lengkap
    tanpa terpotong batas token decoder atau disingkat 'serta X lainnya'.
    """
    if not sources:
        return None
    q_low = question.lower().strip()
    top_txt = sources[0]["text"]
    top_lines = [ln.strip() for ln in top_txt.splitlines() if ln.strip()]
    if len(top_lines) < 3:
        return None

    # 1. Daftar dosen lengkap ('daftar dosen ...', 'siapa saja dosen ...', 'semua dosen ...')
    is_plural_dosen = bool(
        re.search(r"\b(?:dosen|pengajar|guru\s+besar|profesor)\b", q_low)
        and re.search(r"\b(?:daftar|siapa\s+saja|nama\s*-?\s*nama|semua|lengkap)\b", q_low)
    )
    if is_plural_dosen and "Topik: Direktori_Dosen" in top_txt:
        # Kumpulkan semua nama dari chunk #1 (+ chunk lanjutan prodi/fakultas yang sama bila terpecah Bagian 1/2)
        base_title = re.sub(r"^\d+\.\s+", "", top_lines[0])
        base_group = re.sub(r"\s*\(Bagian\s+\d+\)\s*$", "", base_title, flags=re.I).strip()
        # Pastikan judul direktori benar-benar cocok dengan kata pembeda prodi/fakultas di pertanyaan (cegah tabrakan nama dosen)
        q_dir_toks = {
            t for t in tokenize_for_bm25(question)
            if not t.isdigit()
            and t not in _GENERIC_Q_TOKENS
            and t not in {"dosen", "pengajar", "tetap", "daftar", "prodi", "program", "studi", "jurusan", "fakultas", "uinsa", "surabaya", "s1", "s2", "s3", "lengkap", "semua"}
        }
        title_toks = set(tokenize_for_bm25(base_group))
        if q_dir_toks and not (q_dir_toks & title_toks):
            return None
        all_names: list[str] = []
        seen_low: set[str] = set()
        for src in sources:
            stxt = src["text"]
            if "Topik: Direktori_Dosen" not in stxt:
                continue
            slines = [ln.strip() for ln in stxt.splitlines() if ln.strip()]
            stitle = re.sub(r"^\d+\.\s+", "", slines[0]) if slines else ""
            sgroup = re.sub(r"\s*\(Bagian\s+\d+\)\s*$", "", stitle, flags=re.I).strip()
            if sgroup.lower() != base_group.lower():
                continue
            body = " ".join(ln for ln in slines[1:] if not ln.startswith("(Unit:"))
            m_list = re.search(r"(?:meliputi|UINSA Surabaya[^:]*):\s*(.+)$", body)
            if not m_list:
                continue
            for raw_name in m_list.group(1).rstrip(".").split(";"):
                nm = raw_name.strip(" .;")
                if nm and nm.lower() not in seen_low:
                    seen_low.add(nm.lower())
                    all_names.append(nm)
        if len(all_names) >= 2:
            bullets = "\n".join(f"{i}. {nm}" for i, nm in enumerate(all_names, start=1))
            return (
                f"**{base_group}** di UINSA Surabaya (total **{len(all_names)} dosen**, "
                f"sumber resmi `uinsa.ac.id/dosen`):\n\n{bullets}"
            )

    # 2. Daftar lengkap 9 Kepala Laboratorium (bila tidak menanyakan 1 fakultas spesifik)
    is_all_kalab = bool(
        re.search(r"\b(?:kalab|ketua\s+lab(?:oratorium)?|kepala\s+lab(?:oratorium)?)\b", q_low)
        and re.search(r"\b(?:daftar|siapa\s+saja|seluruh|semua|lengkap|9)\b", q_low)
    )
    if is_all_kalab and "Topik: Kepala_Laboratorium" in top_txt:
        kalab_items = [ln.lstrip("- ").strip() for ln in top_lines if ln.startswith("-") and "kepala laboratorium" in ln.lower()]
        if len(kalab_items) >= 2:
            bullets = "\n".join(f"{i}. {item}" for i, item in enumerate(kalab_items, start=1))
            return (
                f"Daftar lengkap **{len(kalab_items)} Kepala Laboratorium (Kalab)** Fakultas UINSA Surabaya "
                f"periode 2026–2030 (pelantikan resmi 23 November 2026):\n\n{bullets}"
            )

    # 3. Daftar lengkap Program Studi suatu fakultas ('daftar prodi ...', 'prodi fst', 'apa saja prodi ...')
    #    Wajib menyebut fakultas atau kata jamak agar kueri 1 prodi spesifik ('apa itu prodi teknik lingkungan') tidak mencetak semua prodi FST
    has_fac_or_plural = bool(
        re.search(
            r"\b(?:fst|saintek|sains\s+dan\s+teknologi|febi|fsh|ftk|ftik|tarbiyah|fuf|ushuluddin|"
            r"fdk|dakwah|fpk|fisip|fahum|fah|adab|kedokteran|pascasarjana|apa\s+saja|daftar|semua|seluruh|sebutkan)\b",
            q_low,
        )
    )
    is_fac_prodi_list = (
        bool(re.search(r"\b(?:prodi|program\s+studi|jurusan)\b", q_low))
        and has_fac_or_plural
        and not re.search(
            r"\b(?:kaprodi|ketua\s+pro|sekprodi|sekretaris\s+pro|dosen|gelar|profil\s+lulusan|"
            r"akreditasi|sejarah|berdiri|beridi|tanggal\s+lahir|ukt|biaya|kalab|lab)\b",
            q_low,
        )
    )
    if is_fac_prodi_list and "Topik: Program_Studi" in top_txt:
        prodi_bullets = [
            ln.lstrip("-* ").strip()
            for ln in top_lines
            if ln.startswith(("-", "*")) and re.search(r"\b(?:S1|S2|S3|Magister|Doktor|Profesi|Jenjang)\b", ln)
        ]
        if len(prodi_bullets) >= 2:
            title = re.sub(r"^\d+\.\s+", "", top_lines[0])
            bullets = "\n".join(f"- {item}" for item in prodi_bullets)
            return f"**{title}** UINSA Surabaya:\n\n{bullets}"

    # 4. Daftar lengkap Jalur Seleksi Masuk / PMB (cegah IndoT5 mencampur deskripsi SNBP dengan Mandiri Prestasi)
    is_pmb_jalur_list = (
        bool(re.search(r"\b(?:jalur\s+(?:seleksi|masuk|pendaftar\w*|pmb|kuliah)|penerimaan\s+mahasiswa\s+baru)\b", q_low))
        and not re.search(
            r"\b(?:daftar\s+ulang|registrasi|berkas|syarat|biaya|formulir|ukt|beasiswa|kedokteran|pascasarjana|s2|s3|jadwal|alur)\b",
            q_low,
        )
    )
    if is_pmb_jalur_list and "Topik: PMB" in top_txt and "jalur seleksi masuk" in top_lines[0].lower():
        body_lines = [ln for ln in top_lines[1:] if not ln.startswith("(Unit:")]
        formatted: list[str] = []
        for ln in body_lines:
            if ln.startswith("- "):
                formatted.append(f"\n**{ln.lstrip('- ').strip()}**")
            elif re.match(r"^\(\d+\)\s+", ln):
                formatted.append(f"- {ln}")
            else:
                formatted.append(ln)
        return "\n".join(formatted).strip()

    return None


_HISTORY_Q_RE = re.compile(r"\b(?:pernah|sebelumnya|terdahulu|mantan|riwayat|masa\s+ke\s+masa|sejarah)\b", re.I)
_LIST_Q_RE = re.compile(r"\b(?:daftar|siapa\s+saja|semua|seluruh|lengkap)\b", re.I)


def _answer_leadership_query(
    question: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Jawaban ekstraktif untuk daftar/riwayat Rektor, Dekanat, dan Kaprodi/Sekprodi.

    IndoT5 cenderung memotong & mencampur nama pada daftar panjang lintas chunk, jadi
    kueri jabatan berbentuk daftar/riwayat/tahun dijawab langsung dari teks dokumen.
    """
    q = normalize_uinsa_terms(question, mode="expand").lower()
    is_hist = bool(_HISTORY_Q_RE.search(q))
    is_list = bool(_LIST_Q_RE.search(q))
    hist_note = (
        "\n\n_Catatan: dokumen referensi UINSA saat ini hanya memuat {what}; "
        "daftar pejabat periode-periode sebelumnya belum tersedia._"
    )

    def _chunk(pred) -> dict[str, Any] | None:
        return next((c for c in chunks if pred(c["text"])), None)

    def _bullets(text: str) -> list[str]:
        out: list[str] = []
        for ln in text.splitlines():
            ln = ln.strip().lstrip("-* ").strip()
            if ln and ln not in out and ":" in ln:
                out.append(ln)
        return out

    # 1. Rektor: daftar dari masa ke masa / rektor pada tahun tertentu
    year_m = re.search(r"\b(19[6-9]\d|20[0-3]\d)\b", q)
    if re.search(r"(?<!wakil )\brektor\b", q) and (is_hist or is_list or year_m):
        src = _chunk(lambda t: "Daftar Lengkap Rektor" in t)
        if src:
            line = next(ln for ln in src["text"].splitlines() if "daftar lengkap Rektor" in ln)
            rows = re.findall(r"\((\d+)\)\s*(.+?)\s*\((?:periode\s+)?(\d{4})-(\d{4})[^)]*\)", line)
            if rows:
                used = [src]
                if year_m and not (is_hist or is_list):
                    y = int(year_m.group(1))
                    hit = [r for r in rows if int(r[2]) <= y < int(r[3])] or [r for r in rows if int(r[3]) == y]
                    if not hit:
                        return NO_INFO_RESPONSE, used
                    _, name, a, b = hit[0]
                    answer = f"Rektor UINSA Surabaya pada tahun {y} adalah **{name}** (menjabat {a}–{b})."
                else:
                    items = "\n".join(f"{i}. {name} ({a}–{b})" for i, name, a, b in rows)
                    answer = (
                        f"Daftar lengkap **{len(rows)} Rektor** IAIN/UIN Sunan Ampel Surabaya "
                        f"dari masa ke masa:\n\n{items}"
                    )
                if re.search(r"\bwakil\s+rektor\b", q):
                    wr_hist = _chunk(lambda t: "Riwayat Wakil Rektor UINSA" in t) if is_hist else None
                    if wr_hist:
                        used.append(wr_hist)
                        wr_lines = [b for b in _bullets(wr_hist["text"]) if b.lower().startswith("periode")]
                        answer += "\n\n**Riwayat Wakil Rektor UINSA (2018–2030):**\n" + "\n".join(f"- {b}" for b in wr_lines)
                    else:
                        wr = _chunk(lambda t: "Topik: Rektorat" in t and "Riwayat Wakil Rektor" not in t)
                        if wr:
                            used.append(wr)
                            wr_lines = [b for b in _bullets(wr["text"]) if b.lower().startswith("wakil rektor")]
                            answer += "\n\n**Wakil Rektor periode 2026–2030:**\n" + "\n".join(f"- {b}" for b in wr_lines)
                            if is_hist:
                                answer += hist_note.format(what="Wakil Rektor periode 2026–2030")
                return answer, used

    # 1b. Riwayat Wakil Rektor saja (tanpa kata 'rektor' terpisah)
    if re.search(r"\bwakil\s+rektor\b", q) and (is_hist or year_m):
        wr_hist = _chunk(lambda t: "Riwayat Wakil Rektor UINSA" in t)
        if wr_hist:
            wr_lines = [b for b in _bullets(wr_hist["text"]) if b.lower().startswith("periode")]
            if year_m and not is_hist:
                y = int(year_m.group(1))
                hit = [b for b in wr_lines if (pm := re.search(r"(\d{4})-(\d{4})", b)) and int(pm.group(1)) <= y <= int(pm.group(2))]
                if hit:
                    return f"Jajaran Wakil Rektor UINSA Surabaya pada tahun {y}:\n\n- {hit[0]}", [wr_hist]
            elif wr_lines:
                return (
                    "Riwayat jajaran **Wakil Rektor UINSA Surabaya** yang tercatat pada dokumen resmi:\n\n"
                    + "\n".join(f"- {b}" for b in wr_lines)
                ), [wr_hist]

    # 2. Dekanat suatu fakultas (daftar / riwayat / jajaran Dekanat = Dekan + Wakil Dekan I-III)
    if re.search(r"\b(?:dekan|dekanat|wakil\s+dekan|wadek)\b", q) and (
        is_hist or is_list or year_m or re.search(r"\bdekanat\b", q)
    ):
        # Cek dahulu apakah tersedia chunk riwayat lintas periode (mis. Riwayat Dekan FST 2014-2030)
        if is_hist or year_m:
            for c in chunks:
                hm = re.match(r"\d+\.\s+Riwayat Dekan dan Wakil Dekan Fakultas (.+?) \((.+?)\)", c["text"])
                if not hm:
                    continue
                acr = [a.strip().lower() for a in hm.group(2).split("/")]
                if hm.group(1).lower() in q or any(re.search(rf"\b{re.escape(a)}\b", q) for a in acr):
                    hlines = [b for b in _bullets(c["text"]) if b.lower().startswith("periode")]
                    if year_m and not is_hist:
                        y = int(year_m.group(1))
                        hit = [b for b in hlines if (pm := re.search(r"(\d{4})-(\d{4})", b)) and int(pm.group(1)) <= y < int(pm.group(2))]
                        if hit:
                            return f"Dekan/Dekanat **Fakultas {hm.group(1)} ({hm.group(2)})** UINSA pada tahun {y}:\n\n- {hit[0]}", [c]
                    elif hlines:
                        return (
                            f"Riwayat **Dekan dan Wakil Dekan Fakultas {hm.group(1)} ({hm.group(2)})** UINSA Surabaya (2014–2030):\n\n"
                            + "\n".join(f"- {b}" for b in hlines)
                        ), [c]
        for c in chunks:
            m = re.match(r"\d+\.\s+Dekanat Fakultas (.+?) \((.+?)\)", c["text"])
            if not m:
                continue
            acr = [a.strip().lower() for a in m.group(2).split("/")]
            if m.group(1).lower() in q or any(re.search(rf"\b{re.escape(a)}\b", q) for a in acr):
                lines = [b for b in _bullets(c["text"]) if re.match(r"(?:Dekan|Wakil Dekan)", b)]
                if not lines:
                    break
                answer = (
                    f"Pimpinan Dekanat **Fakultas {m.group(1)} ({m.group(2)})** UINSA periode 2026–2030:\n\n"
                    + "\n".join(f"- {b}" for b in lines)
                )
                if is_hist:
                    answer += hist_note.format(what="jajaran Dekanat periode 2026–2030")
                return answer, [c]

    # 3. Riwayat Kaprodi/Sekprodi suatu prodi
    if is_hist and re.search(r"\b(?:kaprodi|sekprodi|ketua\s+pro\w*|sekretaris\s+pro\w*)\b", q):
        best: tuple[int, str, dict[str, Any]] | None = None
        for c in chunks:
            if "Topik: Program_Studi" not in c["text"]:
                continue
            for b in _bullets(c["text"]):
                pm = re.match(r"(?:S1|S2|S3|Profesi)\s+(?:Magister\s+|Doktor\s+)?(.+?)(?:\s+\(.*?\))?\s+-\s+", b)
                if pm and pm.group(1).lower() in q and (best is None or len(pm.group(1)) > best[0]):
                    best = (len(pm.group(1)), b, c)
        if best:
            _, line, c = best
            answer = f"Data pejabat prodi yang tercatat di dokumen referensi UINSA:\n\n- {line}"
            if "sekprodi" in q or "sekretaris" in q:
                if "Sekprodi" not in line:
                    answer += "\n\nNama Sekretaris Prodi untuk prodi ini belum tercantum di dokumen referensi."
            answer += hist_note.format(what="pejabat prodi saat ini (dan pejabat sebelumnya bila disebutkan)")
            return answer, [c]

    # 4. Pimpinan atau definisi/tugas Biro / Lembaga / SPI / UPT (PUSTIPD, P2B, Ma'had, IO, LPM, LP2M/IP2M, SPI, Biro AAKK/AUPK)
    q_unit = re.sub(r"\bip2m\b", "lp2m", question, flags=re.IGNORECASE)
    q_unit_low = q_unit.lower()
    is_unit_ask = bool(
        re.search(r"\b(?:ketua|kepala|pimpinan|apa\s+itu|pengertian|fungsi|tugas|jelaskan)\b", q_unit_low)
        or len(q_unit_low.split()) <= 3
    )
    has_unit_name = bool(
        re.search(r"\b(?:pustipd|p2b|ma'?had|mahad|international\s+office|lpm|lp2m|lppm|aakk|aupk)\b", q_unit_low)
        or (
            re.search(r"\b(?:io|spi)\b", q_unit_low)
            and not re.search(r"\b(?:sejarah|peradaban|prodi|jurusan|akreditasi|gelar|kaprodi|sekprodi|dosen|ukt|ipi|uang\s+pangkal)\b", q_unit_low)
        )
    )
    if (
        not _PRIVATE_OR_UNPUBLISHED_RE.search(question)
        and not re.search(r"\b(?:hp|wa|whatsapp|telepon|telp|gaji|rumah|pribadi|password|reset|wi-?fi|sso|biaya|tarif|sewa|toefl|epit|toafl|alat|tes|kursus|kkn)\b", q_unit_low)
        and is_unit_ask
        and has_unit_name
    ):
        unit_toks = {
            t for t in tokenize_for_bm25(q_unit)
            if t not in {"ketua", "kepala", "pimpinan", "siapa", "apa", "itu", "pengertian", "fungsi", "tugas", "jelaskan", "uinsa", "surabaya", "pusat", "unit", "lembaga", "biro"}
        }
        for c in chunks:
            if "Topik: UPT_Pusat" not in c["text"] and "Topik: Biro_Lembaga" not in c["text"]:
                continue
            for b in _bullets(c["text"]):
                if "dipimpin oleh" in b.lower() and unit_toks and (unit_toks & set(tokenize_for_bm25(b.split(":", 1)[0]))):
                    heading = (
                        "Pimpinan unit resmi di UINSA Surabaya (periode 2026–2030):"
                        if re.search(r"\b(?:ketua|kepala|pimpinan)\b", q_unit_low)
                        else "Informasi unit/lembaga resmi di UINSA Surabaya:"
                    )
                    return f"{heading}\n\n- **{b}**", [c]

    return None


def _answer_accreditation_query(
    question: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Jawaban presisi untuk pertanyaan akreditasi prodi/fakultas/institusi UINSA
    agar model tidak mencampur daftar prodi Unggul dan Baik Sekali.
    """
    q_low = question.lower().strip()
    if not re.search(r"\b(?:akreditasi|terakreditasi)\b", q_low):
        return None
    # Jangan tangani kueri kampus lain, prodi fiktif (fallback ke guard), atau biaya/gelar/kaprodi
    if _EXTERNAL_CAMPUS_RE.search(q_low) or re.search(r"\b(?:gelar|kaprodi|sekprodi|biaya|ukt|tarif|beasiswa)\b", q_low):
        return None
    acc_chunks = [c for c in chunks if "Topik: Akreditasi" in c["text"]]
    if not acc_chunks:
        return None

    # 1. Akreditasi institusi UINSA (bila tidak menyebut prodi atau fakultas tertentu)
    q_norm = normalize_uinsa_terms(question, mode="expand").lower()
    if re.search(r"\b(?:institusi|perguruan\s+tinggi|kampus|universitas)\b", q_low) or re.fullmatch(
        r"(?:apa\s+)?(?:status\s+|peringkat\s+)?akreditasi\s+uinsa(?:\s+surabaya)?\??", q_low
    ):
        inst_c = next((c for c in acc_chunks if "Akreditasi Institusi Unggul" in c["text"]), None)
        if inst_c:
            return (
                "UIN Sunan Ampel (UINSA) Surabaya meraih peringkat **Akreditasi Institusi Unggul** "
                "berdasarkan **SK BAN-PT No. 1877/SK/BAN-PT/Ak.Ppj/PT/X/2024**, berlaku **10 April 2024 hingga 10 April 2029**."
            ), [inst_c]

    # 2. Kumpulkan seluruh baris akreditasi per-prodi (`- S1/S2/S3 <Prodi> (<Fak>) - Akreditasi: ...`)
    entries: list[tuple[str, str, str, dict[str, Any]]] = []
    for c in acc_chunks:
        for ln in c["text"].splitlines():
            s = ln.strip()
            if s.startswith("-") and " - Akreditasi:" in s:
                left, right = s.lstrip("- ").split(" - Akreditasi:", 1)
                entries.append((left.strip(), right.strip(), s.lstrip("- ").strip(), c))
    if not entries:
        return None

    # 3. Cek apakah menanyakan akreditasi seluruh prodi pada 1 fakultas (mis. 'akreditasi prodi fst')
    fac_map = {
        "FST": r"\b(?:fst|saintek|sains\s+dan\s+teknologi)\b",
        "FTK": r"\b(?:ftk|ftik|tarbiyah)\b",
        "FUF": r"\b(?:fuf|ushuluddin)\b",
        "FAHUM": r"\b(?:fahum|fah|adab\s+dan\s+humaniora)\b",
        "FSH": r"\b(?:fsh|syariah\s+dan\s+hukum)\b",
        "FEBI": r"\b(?:febi|ekonomi\s+dan\s+bisnis\s+islam)\b",
        "FDK": r"\b(?:fdk|dakwah\s+dan\s+komunikasi)\b",
        "FPK": r"\b(?:fpk|psikologi\s+dan\s+kesehatan)\b",
        "FISIP": r"\b(?:fisip|ilmu\s+sosial\s+dan\s+ilmu\s+politik)\b",
        "FK": r"\b(?:fk|fakultas\s+kedokteran)\b",
        "Pascasarjana": r"\b(?:pascasarjana|pasca\s+sarjana)\b",
    }
    q_toks = set(tokenize_for_bm25(question)) - {
        "akreditasi", "terakreditasi", "status", "peringkat", "prodi", "program", "studi",
        "jurusan", "fakultas", "uinsa", "surabaya", "s1", "s2", "s3", "apa", "berapa",
        "bagaimana", "ban", "pt", "lam", "sk", "nomor", "masa", "berlaku", "daftar", "semua",
    }
    if "sistem" not in q_low:
        q_toks.discard("informasi")

    # Cocokkan prodi spesifik terlebih dahulu (memastikan setiap kata pembeda prodi ada pada nama prodi)
    jenjang_req = re.findall(r"\b(s1|s2|s3|magister|doktor)\b", q_low)
    matched: list[tuple[int, str, str, dict[str, Any]]] = []
    for left, right, full_ln, c in entries:
        left_low = left.lower()
        # Cocokkan nama prodi (sebelum tanda kurung fakultas) agar tidak tertukar kode fakultas
        prodi_part = re.sub(r"\([^)]*\)\s*$", "", left_low).strip()
        prodi_toks = set(tokenize_for_bm25(prodi_part))
        # Ekstrak juga alias setelah '/' (mis. PBI, HES, PAI)
        aliases = [a.strip() for a in re.sub(r"^(?:s1|s2|s3)\s+(?:magister\s+|doktor\s+)?", "", prodi_part).split("/")]
        exact_alias = any(al and re.search(rf"\b{re.escape(al)}\b", q_low) for al in aliases)
        tok_hits = len(q_toks & prodi_toks)
        if exact_alias or (q_toks and tok_hits == len(q_toks)):
            if jenjang_req:
                if not any(re.search(rf"\b{j}\b", left_low) for j in jenjang_req):
                    continue
            matched.append((100 if exact_alias else tok_hits, full_ln, right, c))

    if matched:
        max_sc = max(m[0] for m in matched)
        top_m = [m for m in matched if m[0] == max_sc]
        # Jika user menanyakan Nomor SK / masa berlaku tapi baris prodi tidak mencantumkannya, kembalikan None (biarkan guard menolak)
        if re.search(r"\b(?:nomor\s+sk|no\.?\s*sk)\b", q_low) and not any("no. sk:" in m[2].lower() for m in top_m):
            return None
        used_c: list[dict[str, Any]] = []
        for _, _, _, c in top_m:
            if c not in used_c:
                used_c.append(c)
        if len(top_m) == 1:
            return f"Status akreditasi resmi di UINSA Surabaya:\n\n- **{top_m[0][1]}**", used_c
        bullets = "\n".join(f"- {m[1]}" for m in top_m)
        return f"Status akreditasi resmi di UINSA Surabaya:\n\n{bullets}", used_c

    # 4. Bila tidak ada prodi spesifik tapi menyebut 1 fakultas (mis. 'akreditasi prodi fst')
    for fac_code, pat in fac_map.items():
        if re.search(pat, q_norm, re.I):
            fac_rows = [(full_ln, c) for left, _, full_ln, c in entries if f"({fac_code}" in left or f"/{fac_code})" in left]
            if fac_rows:
                used_c = []
                for _, c in fac_rows:
                    if c not in used_c:
                        used_c.append(c)
                bullets = "\n".join(f"- {ln}" for ln, _ in fac_rows)
                return f"Daftar status akreditasi resmi program studi **{fac_code}** UINSA Surabaya:\n\n{bullets}", used_c

    return None


def _answer_prodi_overview_query(
    question: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Ringkasan profil 1 program studi spesifik ('prodi sistem informasi uinsa', 'apa itu prodi matematika uinsa').

    Menggabungkan fakta terverifikasi dari 3 dokumen resmi (Kaprodi/Sekprodi Doc 04, Gelar & Profil Lulusan Doc 11,
    dan Status Akreditasi Doc 12) agar kueri prodi tunggal tidak tertukar SIAKAD/PUSTIPD, Pascasarjana, atau daftar penuh fakultas.
    """
    q_low = question.lower().strip()
    if not re.search(r"\b(?:prodi|program\s+studi|jurusan)\b", q_low):
        return None
    if _EXTERNAL_CAMPUS_RE.search(q_low) or re.search(
        r"\b(?:kaprodi|ketua\s+pro|sekprodi|sekretaris\s+pro|dosen|pengajar|gelar|profil\s+lulusan|"
        r"akreditasi|sejarah|berdiri|beridi|tanggal\s+lahir|ukt|biaya|tarif|beasiswa|kalab|lab|"
        r"daftar|apa\s+saja|semua|seluruh|sebutkan|kuota|daya\s+tampung)\b",
        q_low,
    ):
        return None
    # Jangan tangani kueri tingkat fakultas (mis. 'prodi fst', 'prodi di fakultas sains dan teknologi')
    if re.search(
        r"\b(?:fakultas|fst|saintek|febi|fsh|ftk|ftik|fuf|fdk|fpk|fisip|fahum|fah|fk|pascasarjana)\b",
        q_low,
    ):
        return None

    q_toks = set(tokenize_for_bm25(question)) - {
        "prodi", "program", "studi", "jurusan", "uinsa", "surabaya", "apa", "itu", "tentang",
        "jelaskan", "info", "informasi", "s1", "s2", "s3", "magister", "doktor",
    }
    if "sistem" in q_low and "informasi" in q_low:
        q_toks.add("informasi")
    if not q_toks:
        return None

    jenjang_req = re.findall(r"\b(s1|s2|s3|magister|doktor)\b", q_low)

    def _match_prodi_bullet(topic_kw: str, sep: str) -> tuple[str, str, dict[str, Any]] | None:
        best: tuple[int, str, str, dict[str, Any]] | None = None
        for c in chunks:
            if topic_kw not in c["text"]:
                continue
            for raw_ln in c["text"].splitlines():
                s = raw_ln.strip()
                if not (s.startswith(("-", "*")) and sep in s):
                    continue
                left, right = s.lstrip("-* ").split(sep, 1)
                left_s = left.strip()
                if not re.match(r"^(?:S1|S2|S3|Profesi)\b", left_s):
                    continue
                if jenjang_req and not any(re.search(rf"\b{j}\b", left_s.lower()) for j in jenjang_req):
                    continue
                prodi_clean = re.sub(r"\([^)]*\)\s*$", "", left_s).strip()
                ptoks = set(tokenize_for_bm25(prodi_clean))
                if q_toks <= ptoks:
                    # Utamakan kecocokan paling tepat (selisih token paling kecil, mis. 'Matematika' bukan 'Pendidikan Matematika')
                    score = 100 - len(ptoks - q_toks)
                    if best is None or score > best[0]:
                        best = (score, left_s, right.strip(), c)
        return (best[1], best[2], best[3]) if best else None

    m_prog = _match_prodi_bullet("Topik: Program_Studi", " - ")
    m_gel = _match_prodi_bullet("Topik: Gelar_Profil_Lulusan", " - ")
    m_acc = _match_prodi_bullet("Topik: Akreditasi", " - Akreditasi:")

    if not (m_prog or m_gel or m_acc):
        # Jika menanyakan nama prodi fiktif (mis. 'apa itu prodi teknik mesin uinsa'), tolak langsung agar
        # tidak tersesat ke riwayat kuliah dosen di kampus lain (Doc 13) atau chunk tidak relevan.
        general_prodi_words = {
            "kampus", "baru", "terbaru", "unggulan", "terbaik", "favorit", "jumlah", "total",
            "berapa", "syarat", "cara", "jalur", "masuk", "pmb", "sks", "kurikulum", "mbkm",
            "kkn", "wisuda", "yudisium", "cuti", "ketentuan", "pindah", "lintas", "online",
        }
        if not (q_toks & general_prodi_words):
            return NO_INFO_RESPONSE, []
        return None

    title_prodi = (m_prog or m_acc or m_gel)[0]
    parts: list[str] = []
    used: list[dict[str, Any]] = []
    if m_prog:
        hdr = re.sub(r"^\d+\.\s+", "", m_prog[2]["text"].splitlines()[0].strip())
        parts.append(f"- **Fakultas & Pimpinan Prodi ({hdr}):** {m_prog[1]}")
        used.append(m_prog[2])
    if m_gel:
        parts.append(f"- **Gelar & Fokus Bidang / Profil Lulusan:** {m_gel[1]}")
        if m_gel[2] not in used:
            used.append(m_gel[2])
    if m_acc:
        parts.append(f"- **Akreditasi Resmi:** {m_acc[1]}")
        if m_acc[2] not in used:
            used.append(m_acc[2])

    return f"Informasi resmi **{title_prodi}** di UINSA Surabaya:\n\n" + "\n".join(parts), used


def _answer_ukt_query(
    question: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Jawaban presisi rincian UKT per fakultas/prodi & struktur Kelompok 1-7 UINSA dari Doc 17."""
    q_low = question.lower().strip()
    is_tarisa_pay = bool(re.search(r"\b(?:tarisa|cara\s+bayar|pembayaran\s+ukt|virtual\s+account)\b", q_low))
    is_ipi_ask = bool(
        re.search(r"\b(?:uang\s+pangkal|uang\s+gedung|ipi)\b", q_low)
        or (re.search(r"\bspi\b", q_low) and re.search(r"\b(?:ukt|biaya|bayar|uang|tarisa|kuliah|ipi)\b", q_low))
    )
    if (is_tarisa_pay or is_ipi_ask) and not _EXTERNAL_CAMPUS_RE.search(q_low) and not re.search(
        r"\b(?:banding|penurunan|keringanan|cuti|beasiswa|kip|daftar\s+ulang|registrasi|berkas|formulir)\b", q_low
    ):
        tarisa_chunks = [c for c in chunks if "Topik: UKT_Tarisa" in c["text"]]
        parts: list[str] = []
        used_t: list[dict[str, Any]] = []
        for c in tarisa_chunks:
            for ln in c["text"].splitlines():
                s = ln.strip().lstrip("- ").strip()
                sl = s.lower()
                if is_tarisa_pay and (sl.startswith("alur pembayaran ukt via tarisa:") or sl.startswith("bank mitra resmi:")):
                    parts.append(f"- {s}")
                    if c not in used_t:
                        used_t.append(c)
                if is_ipi_ask and sl.startswith("bebas uang pangkal / ipi / spi:"):
                    parts.append(f"- {s}")
                    if c not in used_t:
                        used_t.append(c)
        if parts:
            return "Informasi resmi **Pembayaran UKT (Tarisa) & Kebijakan Bebas IPI/SPI** di UINSA Surabaya:\n\n" + "\n".join(parts), used_t

    if not re.search(r"\b(?:ukt|uang\s+kuliah\s+tunggal|biaya\s+kuliah)\b", q_low):
        return None
    if _EXTERNAL_CAMPUS_RE.search(q_low) or re.search(
        r"\b(?:cara\s+bayar|pembayaran|tarisa|virtual\s+account|bank|banding|penurunan|"
        r"keringanan|cuti|beasiswa|kip|denda|rekening|uang\s+pangkal|ipi|spi|formulir|pendaftaran|"
        r"daftar\s+ulang|registrasi|berkas|alur|syarat|pmb|seleksi|jadwal|borang|verifikasi|"
        r"s2|s3|magister|doktor|pascasarjana|spp)\b",
        q_low,
    ):
        return None

    ukt_chunks = [c for c in chunks if "Topik: UKT_Fakultas" in c["text"]]
    if not ukt_chunks:
        return None
    c_struct = next((c for c in ukt_chunks if "Struktur Umum Kelompok UKT" in c["text"]), None)
    fac_entries: list[tuple[str, dict[str, Any]]] = []
    seen_fac: set[str] = set()
    for c in ukt_chunks:
        if c is c_struct:
            continue
        for ln in c["text"].splitlines():
            s = ln.strip()
            if s.startswith("- Fakultas "):
                b = s.lstrip("- ").strip()
                if b not in seen_fac:
                    seen_fac.add(b)
                    fac_entries.append((b, c))
    if not fac_entries:
        return None

    q_exp = normalize_uinsa_terms(question, mode="expand").lower()

    # 1. Cocokkan fakultas eksplisit (FST, FEBI, FSH, FTK, FUF, FDK, FPK, FISIP, FAHUM, FK)
    fac_patterns = [
        ("Fakultas Sains dan Teknologi", r"\b(?:fst|saintek|sains\s+dan\s+teknologi)\b"),
        ("Fakultas Ushuluddin dan Filsafat", r"\b(?:fuf|ushuluddin)\b"),
        ("Fakultas Tarbiyah dan Keguruan", r"\b(?:ftk|ftik|tarbiyah)\b"),
        ("Fakultas Syariah dan Hukum", r"\b(?:fsh|syariah\s+dan\s+hukum)\b"),
        ("Fakultas Ekonomi dan Bisnis Islam", r"\b(?:febi|ekonomi\s+dan\s+bisnis\s+islam)\b"),
        ("Fakultas Dakwah dan Komunikasi", r"\b(?:fdk|dakwah\s+dan\s+komunikasi)\b"),
        ("Fakultas Psikologi dan Kesehatan", r"\b(?:fpk|psikologi\s+dan\s+kesehatan)\b"),
        ("Fakultas Ilmu Sosial dan Ilmu Politik", r"\b(?:fisip|ilmu\s+sosial\s+dan\s+ilmu\s+politik)\b"),
        ("Fakultas Adab dan Humaniora", r"\b(?:fahum|fah|adab\s+dan\s+humaniora)\b"),
        ("Fakultas Kedokteran", r"\b(?:fk|kedokteran)\b"),
    ]
    matched_entry: tuple[str, dict[str, Any]] | None = None
    for fac_prefix, pat in fac_patterns:
        if re.search(pat, q_exp, re.IGNORECASE):
            matched_entry = next(((b, c) for b, c in fac_entries if b.startswith(fac_prefix)), None)
            if matched_entry:
                break

    # 2. Jika belum cocok fakultas, cek nama prodi spesifik di dalam daftar prodi tiap bullet fakultas
    q_rem = set(tokenize_for_bm25(question)) - {
        "ukt", "uang", "kuliah", "tunggal", "biaya", "nominal", "tarif", "berapa", "rupiah",
        "golongan", "kelompok", "per", "semester", "fakultas", "prodi", "program", "studi",
        "jurusan", "uinsa", "surabaya", "s1", "daftar", "semua", "seluruh", "rincian", "kisaran",
        "kisarannya", "sekarang", "terbaru", "mahasiswa", "baru", "camaba", "reguler", "mandiri",
        "snbp", "snbt", "span", "um", "ptkin", "jalur", "apa", "bagaimana", "info", "informasi",
        "ketentuan", "aturan", "sistem", "pasti", "rata", "bayar", "tahun", "terendah", "tertinggi",
        "umum", "apakah", "ada", "saja", "1", "2", "3", "4", "5", "6", "7", "2024", "2025", "2026", "2027",
    }
    if "sistem" in q_low and "informasi" in q_low:
        q_rem.update({"sistem", "informasi"})

    if matched_entry is None and q_rem:
        best: tuple[int, str, dict[str, Any]] | None = None
        for b, c in fac_entries:
            hdr_part = b.split(":", 1)[0]
            htoks = set(tokenize_for_bm25(hdr_part))
            if q_rem <= htoks:
                sc = len(q_rem)
                if best is None or sc > best[0]:
                    best = (sc, b, c)
        if best:
            matched_entry = (best[1], best[2])
        elif not re.search(r"\b(?:terendah|tertinggi|umum|seluruh|semua|daftar|per\s+fakultas)\b", q_low):
            # Menyebut nama prodi/fakultas fiktif (mis. 'ukt teknik mesin uinsa') -> tolak aman
            return NO_INFO_RESPONSE, []

    if matched_entry:
        matched_bullet, matched_chunk = matched_entry
        note = (
            "\n\n_Catatan: Tidak ada Uang Pangkal / IPI / SPI di UINSA. Nominal final per mahasiswa ditetapkan "
            "berdasarkan verifikasi berkas ekonomi di `pmb.uinsa.ac.id` (menu Riwayat Keuangan) dan dibayar lewat `tarisa.uinsa.ac.id`._"
        )
        return f"Rincian kisaran **UKT per semester** di UINSA Surabaya:\n\n- **{matched_bullet}**{note}", [matched_chunk]

    # 3. Kueri umum struktur UKT Kelompok 1-7 / seluruh fakultas
    if re.search(r"\b(?:per\s+fakultas|semua\s+fakultas|seluruh\s+fakultas|daftar\s+ukt)\b", q_low):
        bullets = "\n".join(f"- {b}" for b, _ in fac_entries)
        used_fac: list[dict[str, Any]] = []
        for _, c in fac_entries:
            if c not in used_fac:
                used_fac.append(c)
        return f"Rincian kisaran **UKT per Fakultas** di UINSA Surabaya (bebas Uang Pangkal/IPI/SPI):\n\n{bullets}", used_fac
    if c_struct:
        s_bullets = [ln.lstrip("- ").strip() for ln in c_struct["text"].splitlines() if ln.strip().startswith("- ")]
        bullets = "\n".join(f"- {b}" for b in s_bullets)
        return f"Struktur umum **Kelompok UKT (Golongan 1–7)** UINSA Surabaya:\n\n{bullets}", [c_struct]

    return None


def _answer_uinsa_profile_query(
    question: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Menjawab 5 kueri profil inti UINSA secara presisi & lengkap langsung dari korpus resmi:
    (1) kepanjangan/singkatan UINSA (termasuk typo 'kapampangan'), (2) tokoh inspirasi nama UINSA (Sunan Ampel),
    (3) daftar lengkap 10 fakultas + Pascasarjana, (4) konsep paradigma Integrated Twin-Towers,
    dan (5) kelebihan/keunggulan resmi UINSA dibanding universitas lain.
    """
    q_low = question.lower().strip()
    if _EXTERNAL_CAMPUS_RE.search(q_low) and not re.search(r"\b(?:uinsa|sunan\s+ampel)\b", q_low):
        return None

    def _find_chunk(pred) -> dict[str, Any] | None:
        return next((c for c in chunks if pred(c["text"])), None)

    # 1. Kepanjangan / singkatan / arti nama UINSA (tangani typo 'kapampangan' -> 'kepanjangan')
    if re.search(r"\b(?:kepanjangan|kapampangan|singkatan|akronim|panjangannya)\b", q_low) and re.search(
        r"\buinsa\b", q_low
    ):
        c_id = _find_chunk(lambda t: "Identitas Umum dan Status PTN-BLU" in t)
        if c_id:
            return (
                "**UINSA** merupakan singkatan dari **Universitas Islam Negeri Sunan Ampel Surabaya**, "
                "Perguruan Tinggi Keagamaan Islam Negeri (PTKIN) berstatus **PTN-BLU** di bawah Kementerian Agama RI "
                "yang berkedudukan di Surabaya, Jawa Timur (resmi bertransformasi dari IAIN Sunan Ampel menjadi UIN "
                "pada 2 Oktober 2013 melalui Perpres No. 65 Tahun 2013)."
            ), [c_id]

    # 2. Tokoh inspirasi penamaan UINSA (Sunan Ampel / Raden Rahmat, Wali Songo)
    if (
        re.search(r"\b(?:tokoh|inspirasi|asal\s+(?:usul\s+)?nama|diambil\s+dari\s+nama|mengambil\s+nama|siapa\s+sunan\s+ampel)\b", q_low)
        and re.search(r"\b(?:uinsa|sunan\s+ampel)\b", q_low)
        and not re.search(r"\b(?:rektor|dekan|kaprodi|sekprodi|dosen|alumni)\b", q_low)
    ):
        c_id = _find_chunk(lambda t: "Sunan Ampel (Raden Rahmat)" in t)
        if c_id:
            return (
                "Tokoh yang menjadi inspirasi penamaan **UIN Sunan Ampel (UINSA) Surabaya** adalah "
                "**Sunan Ampel (Raden Rahmat)**, salah satu tokoh **Wali Songo** (9 wali Allah penyebar agama Islam "
                "terkemuka di Nusantara/Jawa) yang pusat dakwahnya berada di kawasan Ampel, Surabaya."
            ), [c_id]

    # 3. Daftar lengkap seluruh Fakultas di UINSA (10 Fakultas + Pascasarjana)
    if (
        re.search(r"\bfakultas\b", q_low)
        and re.search(r"\b(?:apa\s+saja|daftar|sebutkan|jelaskan|seluruh|semua|berapa|yang\s+ada)\b", q_low)
        and not re.search(
            r"\b(?:dekan|dekanat|wadek|wakil\s+dekan|prodi|program\s+studi|jurusan|kaprodi|sekprodi|"
            r"dosen|ukt|biaya|tarif|akreditasi|kalab|lab|berdiri|tanggal\s+lahir|kampus\s+[12]|"
            r"fst|saintek|febi|fsh|ftk|ftik|fuf|fdk|fpk|fisip|fahum|fah|fk|kedokteran)\b",
            q_low,
        )
    ):
        fac_chunks = [c for c in chunks if "Topik: Dekanat" in c["text"]]
        if fac_chunks:
            k1_items: list[str] = []
            k2_items: list[str] = []
            pasca_item: str | None = None
            used_c: list[dict[str, Any]] = []
            for c in fac_chunks:
                txt = c["text"]
                m_fac = re.search(r"Dekanat\s+(Fakultas\s+.+?\([^)]+\))", txt)
                if m_fac:
                    fac_name = m_fac.group(1).strip()
                    m_dek = re.search(r"-\s*Dekan[^:]*:\s*(.+)", txt)
                    dek_str = f" — Dekan: {m_dek.group(1).strip()}" if m_dek else ""
                    if "Kampus 2 Gunung Anyar" in txt:
                        k2_items.append(f"{fac_name}{dek_str}")
                    else:
                        k1_items.append(f"{fac_name}{dek_str}")
                    if c not in used_c:
                        used_c.append(c)
                elif "Pimpinan Pascasarjana UINSA" in txt:
                    m_dir = re.search(r"-\s*Direktur Pascasarjana:\s*(.+)", txt)
                    pasca_item = f"Program Pascasarjana (S2 & S3, Kampus 1 Ahmad Yani)" + (
                        f" — Direktur: {m_dir.group(1).strip()}" if m_dir else ""
                    )
                    if c not in used_c:
                        used_c.append(c)
            total_fac = len(k1_items) + len(k2_items)
            if total_fac >= 5:
                lines_out = [
                    f"UIN Sunan Ampel (UINSA) Surabaya memiliki **{total_fac} Fakultas** dan **1 Program Pascasarjana** yang tersebar di dua kampus:\n",
                    "**Kampus 1 Ahmad Yani (Jl. A. Yani No. 117, Surabaya):**",
                    *(f"{i}. {item}" for i, item in enumerate(k1_items, start=1)),
                    "\n**Kampus 2 Gunung Anyar (Jl. Dr. Ir. H. Soekarno No. 682 / MERR, Surabaya):**",
                    *(f"{i}. {item}" for i, item in enumerate(k2_items, start=len(k1_items) + 1)),
                ]
                if pasca_item:
                    lines_out.append(f"\n**Pascasarjana:**\n- {pasca_item}")
                return "\n".join(lines_out), used_c[:3]

    # 4. Konsep / Paradigma Keilmuan Integrated Twin-Towers
    if re.search(r"\b(?:twin[\s-]+towers?|menara\s+kembar)\b", q_low) and not re.search(
        r"\bprofil\s+lulusan\b", q_low
    ):
        c_tt = _find_chunk(lambda t: "Paradigma Keilmuan Integrated Twin-Towers" in t)
        if c_tt:
            return (
                "Konsep **Integrated Twin-Towers** (*Menara Kembar Tersambung*) adalah paradigma keilmuan khas UINSA Surabaya "
                "yang memaknai bahwa **ilmu-ilmu keislaman**, **ilmu sosial-humaniora**, serta **sains dan teknologi** "
                "tumbuh dan berkembang secara kokoh sesuai karakter metodologis masing-masing pada dua menara keilmuan, "
                "namun dihubungkan oleh **jembatan dialog, integrasi, dan kolaborasi multidisipliner**.\n\n"
                "Tujuan paradigma ini bukan *Islamisasi sains*, melainkan **Islamisasi nalar**. "
                "Simbol paradigma ini tercermin pada logo resmi UINSA serta arsitektur gedung kembar utama di Kampus 1 Ahmad Yani."
            ), [c_tt]

    # 5. Kelebihan / keunggulan UINSA dibanding universitas lain
    if re.search(
        r"\b(?:kelebihan|keunggulan|keistimewaan|mengapa\s+memilih|kenapa\s+memilih|alasan\s+memilih|unggulan\s+uinsa)\b",
        q_low,
    ) and re.search(r"\buinsa\b", q_low):
        c_prof = _find_chunk(lambda t: "Identitas Umum dan Status PTN-BLU" in t)
        c_tt = _find_chunk(lambda t: "Paradigma Keilmuan Integrated Twin-Towers" in t)
        c_acc = _find_chunk(lambda t: "Akreditasi Institusi Unggul" in t)
        c_ukt = _find_chunk(lambda t: "Bebas Uang Pangkal / IPI / SPI" in t)
        used = [c for c in (c_prof, c_tt, c_acc, c_ukt) if c is not None]
        if used:
            return (
                "Berdasarkan dokumen resmi UINSA Surabaya, berikut **keunggulan utama UINSA** dibandingkan banyak perguruan tinggi lain:\n\n"
                "1. **Akreditasi Institusi Unggul & Rekognisi Internasional:** Terakreditasi **Unggul** oleh BAN-PT (SK No. 1877/SK/BAN-PT/Ak.Ppj/PT/X/2024 hingga 2029), puluhan prodi terakreditasi Unggul, serta akreditasi internasional (FIBAA/ASIIN) dengan agenda *UINSA Goes Global*.\n"
                "2. **Paradigma Keilmuan Khas *Integrated Twin-Towers*:** Mengintegrasikan ilmu keislaman, sosial-humaniora, dan sains-teknologi secara multidisipliner (*Islamisasi nalar*) dengan karakter lulusan *Ulul Albab* (*Smart, Pious, and Honorable*).\n"
                "3. **Bebas Uang Pangkal / IPI / SPI di Seluruh Jalur Masuk:** Baik SNBP, SNBT, SPAN-PTKIN, UM-PTKIN, maupun Jalur Mandiri (termasuk Fakultas Kedokteran) tanpa uang gedung, dengan sistem UKT berkeadilan mulai Rp400.000/semester.\n"
                "4. **Status PTN-BLU & 10 Fakultas Lengkap + Pascasarjana:** Mencakup rumpun keislaman, pendidikan, hukum, ekonomi & bisnis Islam, psikologi-gizi, sains-teknologi, hingga Fakultas Kedokteran (diluncurkan 2025).\n"
                "5. **Lokasi Strategis 2 Kampus di Surabaya & Ekosistem Beasiswa Lengkap:** Kampus 1 (Jl. Ahmad Yani) dan Kampus 2 (MERR Gunung Anyar) terhubung Suroboyo Bus, didukung KIP Kuliah, Beasiswa Indonesia Bangkit (BIB Kemenag–LPDP), BI/GenBI, BAZNAS/UPZ, serta pembinaan bahasa (P2B) dan Ma'had Al-Jami'ah."
            ), used[:3]

    return None


class UinsaGPTEngine:
    """Mesin tanya-jawab UINSA berbasis Hybrid RAG (FAISS + BM25) dan IndoT5-base."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        vectorstore_dir: str | Path = DEFAULT_VECTORSTORE_DIR,
        raw_dir: str | Path = DEFAULT_RAW_DIR,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        force_mock: bool = False,
        rrf_k: int = 5,
        chunk_size: int = 250,
        chunk_overlap: int = 50,
        model_repo_id: str | None = None,
        model_url: str | None = None,
        low_mem: bool | None = None,
        skip_faiss: bool | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_repo_id = (model_repo_id or os.environ.get("UINSAGPT_MODEL_REPO") or "").strip() or None
        self.model_url = (model_url or os.environ.get("UINSAGPT_MODEL_URL") or "").strip() or None
        if low_mem is None:
            env_lm = os.environ.get("UINSAGPT_LOW_MEM", "").strip().lower()
            # Aktif otomatis di Streamlit Community Cloud (/mount/src, batas RAM 2,7 GB) agar total RAM ~1,48 GB bukan ~2,83 GB
            self.low_mem = (env_lm in ("1", "true")) if env_lm else _is_cloud_mount()
        else:
            self.low_mem = bool(low_mem)
        if skip_faiss is None:
            self.skip_faiss = os.environ.get("UINSAGPT_SKIP_FAISS", "").strip().lower() in ("1", "true")
        else:
            self.skip_faiss = bool(skip_faiss)
        self.vectorstore_dir = Path(vectorstore_dir)
        self.raw_dir = Path(raw_dir)
        self.embedding_model_name = embedding_model_name
        self.rrf_k = rrf_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # State model generatif
        self.is_mock_mode: bool = True
        self.model_status_reason: str = ""
        self.tokenizer: Any = None
        self.model: Any = None
        self.device: str = "mock"
        self._torch: Any = None
        self._extra_token_ids: list[int] = []

        # State retriever
        self.retriever_mode: str = "uninitialized"
        self.chunks: list[dict[str, Any]] = []
        self.bm25_index: Any = None
        self.faiss_index: Any = None
        self.embedder: Any = None

        self._load_generator(force_mock=force_mock)
        self._load_retriever()

    def _resolve_model_source(self) -> tuple[str | None, str]:
        """Menentukan sumber bobot model: lokal -> cache disk (~/.cache) -> HF Hub Repo -> unduh ZIP GitHub Release."""
        if _has_finetuned_model(self.model_dir):
            return str(self.model_dir), ""
        for cand in (Path.home() / ".cache" / "uinsagpt_model_v14", Path(tempfile.gettempdir()) / "uinsagpt_model_v14"):
            if _has_finetuned_model(cand):
                return str(cand), ""

        is_offline = (
            os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true")
            or os.environ.get("TRANSFORMERS_OFFLINE", "").lower() in ("1", "true")
        )
        if is_offline:
            return None, (
                f"Bobot model belum ditemukan di '{self.model_dir}' (mode offline aktif). "
                "Menggunakan Mock Mode otomatis."
            )

        if self.model_repo_id:
            return self.model_repo_id, ""

        download_url = self.model_url or DEFAULT_MODEL_URL
        try:
            logger.info("Mengunduh bobot Fine-Tuned IndoT5 V14 dari %s ...", download_url)
            extracted_dir = _download_model_zip(download_url, self.model_dir)
            return str(extracted_dir), ""
        except Exception as exc:
            return None, (
                f"Bobot model belum tersedia secara lokal di '{self.model_dir}' dan unduhan otomatis gagal ({exc}). "
                "Pastikan rilis model (v14-model) sudah diunggah atau atur UINSAGPT_MODEL_REPO / UINSAGPT_MODEL_URL "
                "di Streamlit Secrets. Menggunakan Mock Mode otomatis."
            )

    def _load_generator(self, force_mock: bool) -> None:
        """Memuat model fine-tuned IndoT5 (lokal, HF Hub, atau unduhan Release) atau fallback ke Mock Mode."""
        if force_mock:
            self.is_mock_mode = True
            self.device = "mock"
            self.model_status_reason = "Mock Mode diaktifkan secara manual."
            return

        model_source, fail_reason = self._resolve_model_source()
        if not model_source:
            self.is_mock_mode = True
            self.device = "mock"
            self.model_status_reason = fail_reason
            logger.warning(self.model_status_reason)
            return

        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(model_source)
            # Tekan token sentinel pra-latihan T5 (<extra_id_0..99>) agar kata pertama jawaban tidak terpotong
            self._extra_token_ids = [
                tid
                for tid in (self.tokenizer.convert_tokens_to_ids(f"<extra_id_{i}>") for i in range(100))
                if tid is not None and tid != self.tokenizer.unk_token_id
            ]
            use_low_mem = (not torch.cuda.is_available()) and self.low_mem
            load_kwargs: dict[str, Any] = {
                "low_cpu_mem_usage": True,
                "dtype": torch.bfloat16 if use_low_mem else torch.float32,
            }
            try:
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_source, **load_kwargs)
            except TypeError:
                if "dtype" in load_kwargs:
                    load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_source, **load_kwargs)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            self.model.eval()
            gc.collect()
            self.is_mock_mode = False
            prec = "BF16" if use_low_mem else "FP32"
            self.model_status_reason = f"Model Fine-Tuned IndoT5-base aktif ({self.device.upper()} · {prec})."
            logger.info(self.model_status_reason)
        except Exception as exc:
            self.is_mock_mode = True
            self.device = "mock"
            self.tokenizer = None
            self.model = None
            self.model_status_reason = (
                f"Gagal memuat model fine-tuned ({exc}); fallback ke Mock Mode."
            )
            logger.exception(self.model_status_reason)

    def _load_retriever(self) -> None:
        """Memuat indeks Hybrid FAISS + BM25 dari chunks.json (tanpa pickle.load), atau fallback ke data/raw."""
        faiss_path = self.vectorstore_dir / "faiss_index.bin"
        chunks_path = self.vectorstore_dir / "chunks.json"
        meta_path = self.vectorstore_dir / "index_meta.json"

        if faiss_path.is_file() and chunks_path.is_file():
            with chunks_path.open("r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            # Bangun BM25Okapi langsung dari chunks.json (<15 ms) agar bebas risiko deserialisasi pickle
            tokenized = [tokenize_for_bm25(c.get("normalized_text") or c["text"]) for c in self.chunks]
            self.bm25_index = BM25Okapi(tokenized) if tokenized else None

            if meta_path.is_file():
                with meta_path.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.embedding_model_name = meta.get(
                    "embedding_model", self.embedding_model_name
                )

            if self.skip_faiss:
                self.faiss_index = None
                self.embedder = None
                self.retriever_mode = "bm25_chunks"
                logger.info("UINSAGPT_SKIP_FAISS aktif; menggunakan BM25 atas chunks.json (%d chunk).", len(self.chunks))
                return

            try:
                import faiss
                import torch
                from sentence_transformers import SentenceTransformer

                self.faiss_index = faiss.read_index(str(faiss_path))
                if self.low_mem and not torch.cuda.is_available():
                    try:
                        self.embedder = SentenceTransformer(
                            self.embedding_model_name,
                            device="cpu",
                            model_kwargs={"dtype": torch.bfloat16},
                        )
                    except TypeError:
                        self.embedder = SentenceTransformer(
                            self.embedding_model_name,
                            device="cpu",
                            model_kwargs={"torch_dtype": torch.bfloat16},
                        )
                else:
                    self.embedder = SentenceTransformer(self.embedding_model_name)
                gc.collect()
                self.retriever_mode = "hybrid_rrf"
                logger.info(
                    "Hybrid Retriever (FAISS + BM25 RRF) siap (%d chunk).",
                    len(self.chunks),
                )
                return
            except Exception as exc:
                # Jika di lokal belum bisa mengunduh model embedding, tetap jalankan BM25 dari chunks.json
                self.faiss_index = None
                self.embedder = None
                self.retriever_mode = "bm25_chunks"
                logger.warning(
                    "FAISS/Embedder tidak dapat dimuat (%s). "
                    "Retriever beralih ke BM25 atas chunks.json.",
                    exc,
                )
                return

        # Fallback jika vectorstore/ masih kosong: bangun indeks BM25 in-memory dari data/raw/
        self._init_in_memory_demo_retriever()

    def _init_in_memory_demo_retriever(self) -> None:
        """Membangun retriever BM25 in-memory dari data/raw untuk pengujian Mock Mode."""
        if not self.raw_dir.exists():
            self.chunks = []
            self.bm25_index = None
            self.retriever_mode = "empty"
            logger.warning("Direktori data/raw tidak ditemukan: %s", self.raw_dir)
            return

        documents = load_documents_from_dir(self.raw_dir)
        chunks: list[dict[str, Any]] = []
        chunk_id = 0
        for doc in documents:
            doc_chunks = chunk_text(
                doc["text"], chunk_size=self.chunk_size, overlap=self.chunk_overlap
            )
            for local_idx, chunk in enumerate(doc_chunks):
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "source": doc["source"],
                        "chunk_index": local_idx,
                        "text": chunk,
                        "normalized_text": normalize_uinsa_terms(chunk, mode="expand"),
                    }
                )
                chunk_id += 1

        self.chunks = chunks
        tokenized_corpus = [tokenize_for_bm25(c["normalized_text"]) for c in chunks]
        if not tokenized_corpus:
            self.bm25_index = None
            self.retriever_mode = "empty"
            return

        self.bm25_index = BM25Okapi(tokenized_corpus)

        self.retriever_mode = "in_memory_demo"
        logger.info(
            "In-memory BM25 Demo Retriever aktif (%d chunk dari data/raw).",
            len(self.chunks),
        )

    def get_status(self) -> dict[str, Any]:
        """Mengembalikan ringkasan status engine untuk ditampilkan di UI atau logging."""
        return {
            "mode": "mock" if self.is_mock_mode else "active",
            "is_mock_mode": self.is_mock_mode,
            "model_loaded": not self.is_mock_mode,
            "device": self.device,
            "retriever_mode": self.retriever_mode,
            "num_chunks": len(self.chunks),
            "status_reason": self.model_status_reason,
        }

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Mengambil top-k potongan dokumen paling relevan menggunakan Hybrid RRF."""
        if not query or not query.strip() or not self.chunks or top_k <= 0:
            return []

        cleaned_query = clean_text(query)
        expanded_query = normalize_uinsa_terms(cleaned_query, mode="expand")
        candidate_k = min(len(self.chunks), max(top_k * 10, 60))
        is_lecturer_query = bool(_LECTURER_Q_RE.search(cleaned_query))

        faiss_ranks: dict[int, int] = {}
        faiss_scores: dict[int, float] = {}
        bm25_ranks: dict[int, int] = {}
        bm25_scores: dict[int, float] = {}

        # 1. Dense retrieval (FAISS dengan prefix 'query: ' untuk E5)
        if self.faiss_index is not None and self.embedder is not None:
            import numpy as np

            q_vec = self.embedder.encode(
                [f"query: {expanded_query}"],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            q_vec = np.asarray(q_vec, dtype=np.float32)
            scores, indices = self.faiss_index.search(q_vec, candidate_k)
            for rank_pos, (idx, score) in enumerate(
                zip(indices[0], scores[0]), start=1
            ):
                if int(idx) >= 0:
                    faiss_ranks[int(idx)] = rank_pos
                    faiss_scores[int(idx)] = float(score)

        # 2. Lexical retrieval (BM25) — deduplikasi token kueri agar ekspansi singkatan tidak menenggelamkan nama prodi
        q_tokens = list(dict.fromkeys(tokenize_for_bm25(cleaned_query)))
        if self.bm25_index is not None and q_tokens:
            raw_scores = self.bm25_index.get_scores(q_tokens)
            ranked_bm25 = sorted(
                enumerate(raw_scores), key=lambda item: float(item[1]), reverse=True
            )
            positive_ranked = [
                (idx, float(score))
                for idx, score in ranked_bm25[:candidate_k]
                if float(score) > 0.0
            ]
            for rank_pos, (idx, score) in enumerate(positive_ranked, start=1):
                bm25_ranks[idx] = rank_pos
                bm25_scores[idx] = score

        # 3. Reciprocal Rank Fusion (RRF)
        candidate_ids = set(faiss_ranks.keys()) | set(bm25_ranks.keys())
        if not candidate_ids:
            return []

        non_person_toks = _ROLE_OR_PREFIX_TOKENS | _GENERIC_Q_TOKENS | {
            "saintek", "lingkungan", "sipil", "arsitektur", "biologi", "matematika",
            "kelautan", "informasi", "sistem", "data", "akuntansi", "komunikasi",
            "psikologi", "gizi", "sosiologi", "politik", "hubungan", "internasional",
            "kedokteran", "bahasa", "inggris", "arab", "indonesia", "sejarah", "agama",
            "keluarga", "pidana", "negara", "falak", "mazhab", "dakwah", "konseling",
            "bimbingan", "masyarakat", "hadis", "tafsir", "filsafat", "tasawuf",
            "zakat", "wakaf", "pascasarjana", "gelar", "profil", "lulusan", "akreditasi",
            "beasiswa", "kurikulum", "sks", "mbkm", "wisuda", "yudisium", "turnitin",
        }
        person_hint_toks = {t for t in q_tokens if not t.isdigit() and t not in non_person_toks}

        is_degree_query = bool(re.search(r"\b(?:gelar|profil\s+lulusan|bergelar|prospek|karier|karir)\b", cleaned_query, re.IGNORECASE))
        is_accred_query = bool(re.search(r"\b(?:akreditasi|unggul|baik\s+sekali|fibaa|asiin|ban-pt|lam-?infokom|lamdik|lamemba)\b", cleaned_query, re.IGNORECASE))
        is_kalab_query = bool(re.search(r"\b(?:kalab|ketua\s+lab(?:oratorium)?|kepala\s+lab(?:oratorium)?)\b", cleaned_query, re.IGNORECASE))
        is_person_profile_query = _is_person_education_query(cleaned_query) or bool(_PERSON_SPEC_Q_RE.search(cleaned_query))
        is_plural_lecturer_query = bool(
            is_lecturer_query and re.search(r"\b(?:siapa\s+saja|daftar|nama\s+dosen|semua\s+dosen)\b", cleaned_query, re.IGNORECASE)
        )
        plural_prodi_toks = (
            {
                t for t in q_tokens
                if not t.isdigit()
                and t not in _GENERIC_Q_TOKENS
                and t not in {"dosen", "pengajar", "tetap", "daftar", "prodi", "program", "studi", "jurusan", "fakultas", "uinsa", "surabaya", "s1", "s2", "s3", "lengkap", "semua"}
            }
            if is_plural_lecturer_query
            else set()
        )
        is_pmb_jalur_query = bool(
            re.search(r"\b(?:jalur\s+(?:seleksi|masuk|pendaftar\w*|pmb|kuliah)|seleksi\s+masuk|penerimaan\s+mahasiswa\s+baru)\b", cleaned_query, re.IGNORECASE)
            and not re.search(r"\b(?:kedokteran|pascasarjana|syarat|biaya|formulir|daftar\s+ulang|registrasi|berkas|alur)\b", cleaned_query, re.IGNORECASE)
        )
        is_unit_head_query = bool(
            re.search(r"\b(?:ketua|kepala|pimpinan)\b", cleaned_query, re.IGNORECASE)
            and re.search(
                r"\b(?:pustipd|p2b|ma'?had|mahad|perpustakaan|io|international\s+office|lpm|lp2m|lppm|spi|biro|aakk|aupk|pusbis)\b",
                cleaned_query,
                re.IGNORECASE,
            )
        )
        is_history_or_past_year = bool(_HISTORY_Q_RE.search(cleaned_query)) or any(
            int(y) < 2026 for y in re.findall(r"\b(19\d{2}|20\d{2})\b", cleaned_query)
        )
        is_it_reset_query = bool(
            re.search(r"\b(?:kata\s+sandi|reset\s+(?:akun|password|kata\s+sandi)|lupa\s+password|helpdesk|email\s+institusi|wi-?fi\s+kampus)\b", cleaned_query, re.IGNORECASE)
        ) and not is_unit_head_query
        is_prodi_role_query = bool(
            re.search(r"\b(?:kaprodi|ketua\s+pro(?:gram\s+)?studi|sekprodi|sekretaris\s+pro(?:di|gram\s+studi))\b", cleaned_query, re.IGNORECASE)
        )
        prodi_role_toks = (
            {t for t in q_tokens if not t.isdigit() and t not in _GENERIC_Q_TOKENS and t not in _ROLE_OR_PREFIX_TOKENS}
            if is_prodi_role_query
            else set()
        )
        # Identifikasi unit fakultas eksplisit pada kueri agar Topik: Program_Studi fakultas target langsung #1
        queried_fac_units = [
            unit_code
            for unit_code, pat in (
                ("FST", r"\b(?:fst|saintek|sains\s+dan\s+teknologi)\b"),
                ("FEBI", r"\b(?:febi|ekonomi\s+dan\s+bisnis\s+islam)\b"),
                ("FSH", r"\b(?:fsh|syariah\s+dan\s+hukum)\b"),
                ("FTK", r"\b(?:ftk|ftik|tarbiyah)\b"),
                ("FUF", r"\b(?:fuf|ushuluddin)\b"),
                ("FDK", r"\b(?:fdk|dakwah\s+dan\s+komunikasi)\b"),
                ("FPK", r"\b(?:fpk|psikologi\s+dan\s+kesehatan)\b"),
                ("FISIP", r"\b(?:fisip|ilmu\s+sosial\s+dan\s+ilmu\s+politik)\b"),
                ("FAHUM", r"\b(?:fahum|fah|adab\s+dan\s+humaniora)\b"),
                ("FK", r"\b(?:fk|kedokteran)\b"),
            )
            if re.search(pat, cleaned_query, re.IGNORECASE)
        ]
        is_single_prodi_query = (
            bool(re.search(r"\b(?:prodi|program\s+studi|jurusan)\b", cleaned_query, re.IGNORECASE))
            and not queried_fac_units
            and not re.search(r"\b(?:apa\s+saja|daftar|semua|seluruh|sebutkan)\b", cleaned_query, re.IGNORECASE)
            and not (
                is_lecturer_query or is_kalab_query or is_person_profile_query
                or is_accred_query or is_prodi_role_query or is_unit_head_query
            )
        )
        single_prodi_toks = (
            {
                t for t in q_tokens
                if not t.isdigit()
                and t not in _GENERIC_Q_TOKENS
                and t not in {"prodi", "program", "studi", "jurusan", "fakultas", "uinsa", "surabaya", "s1", "s2", "s3"}
            }
            if is_single_prodi_query
            else set()
        )
        is_prodi_list_query = (
            (
                bool(re.search(r"\b(?:prodi|program\s+studi|jurusan)\b", cleaned_query, re.IGNORECASE))
                and not single_prodi_toks
            )
            or (_has_anchor_entity(cleaned_query) and len(cleaned_query.split()) <= 4)
        ) and not (
            is_lecturer_query
            or is_kalab_query
            or is_person_profile_query
            or is_degree_query
            or is_accred_query
            or is_prodi_role_query
            or is_unit_head_query
            or re.search(r"\b(?:dekan|dekanat|wadek|wakil\s+dekan|berdiri|beridi|tanggal\s+lahir|tahun\s+berdiri|sejarah|ukt|biaya)\b", cleaned_query, re.IGNORECASE)
        )

        is_univ_grad_profile = bool(
            re.search(r"\b(?:profil\s+lulusan|smart|pious|honorable|ulul\s+albab)\b", cleaned_query, re.IGNORECASE)
        ) and not _has_anchor_entity(cleaned_query) and not re.search(
            r"\b(?:sistem\s+informasi|teknik\s+(?:lingkungan|sipil)|arsitektur|biologi|matematika|kelautan|gizi|psikologi|sosiologi|politik|komunikasi|hukum|akuntansi|manajemen|ekonomi|sastra|pai|pba|pbi)\b",
            cleaned_query,
            re.IGNORECASE,
        )

        fused: list[tuple[int, float]] = []
        for idx in candidate_ids:
            rrf_score = 0.0
            if idx in faiss_ranks:
                rrf_score += 1.0 / (self.rrf_k + faiss_ranks[idx])
            if idx in bm25_ranks:
                # Bobot BM25 lebih tinggi agar kecocokan istilah spesifik (kaprodi, sekprodi, alamat, nama pejabat) menjadi top-1/top-2
                rrf_score += 2.5 / (self.rrf_k + bm25_ranks[idx])
            ch_txt = self.chunks[idx]["text"]
            if not is_lecturer_query and ("Topik: Direktori_Dosen" in ch_txt or "Topik: Profil_Dosen" in ch_txt):
                # Jangan biarkan chunk direktori/profil dosen membajak kueri umum fakultas/prodi (mis. 'prodi fst')
                body_after_colon = ch_txt.split(":", 2)[-1].lower()
                hits_person_name = bool(person_hint_toks) and any(
                    re.search(rf"\b{re.escape(t)}\b", body_after_colon) for t in person_hint_toks
                )
                if not hits_person_name and not (is_person_profile_query and "Topik: Profil_Dosen" in ch_txt):
                    rrf_score *= 0.15
            if is_kalab_query:
                if "Topik: Kepala_Laboratorium" in ch_txt:
                    rrf_score *= 1.80
                elif "Topik: Profil_Dosen" in ch_txt or "Topik: Direktori_Dosen" in ch_txt:
                    rrf_score *= 0.15
            if is_person_profile_query and "Topik: Profil_Dosen" in ch_txt:
                rrf_score *= 1.55
            if is_plural_lecturer_query:
                if "Topik: Direktori_Dosen" in ch_txt:
                    first_line = ch_txt.splitlines()[0].lower()
                    title_toks = set(tokenize_for_bm25(first_line))
                    if plural_prodi_toks:
                        matched_t = len(plural_prodi_toks & title_toks)
                        if matched_t == len(plural_prodi_toks):
                            rrf_score *= 2.40
                        elif matched_t >= max(1, len(plural_prodi_toks) - 1):
                            rrf_score *= 1.85
                        elif matched_t == 0:
                            rrf_score *= 0.20
                    else:
                        rrf_score *= 1.75 if "lintas prodi" not in first_line else 1.15
                else:
                    rrf_score *= 0.40
            if is_pmb_jalur_query and "Topik: PMB" in ch_txt:
                first_line = ch_txt.splitlines()[0].lower()
                if "jalur seleksi" in first_line:
                    rrf_score *= 2.20
                elif "persyaratan" in first_line or "registrasi ulang" in first_line:
                    rrf_score *= 0.40
            if re.search(r"\b(?:tarisa|cara\s+bayar|virtual\s+account|banding|keringanan|bank\s+mitra|ipi|spi|uang\s+pangkal)\b", cleaned_query, re.IGNORECASE):
                if "Topik: UKT_Tarisa" in ch_txt:
                    rrf_score *= 1.95
                    if "tarisa" in cleaned_query.lower() and "layanan aplikasi tarisa" in ch_txt.splitlines()[0].lower():
                        rrf_score *= 1.35
                elif "Topik: UKT_Fakultas" in ch_txt:
                    rrf_score *= 0.45
            if is_it_reset_query and "Topik: Layanan_IT_PUSTIPD" in ch_txt:
                rrf_score *= 2.10
            if is_unit_head_query:
                if "Topik: UPT_Pusat" in ch_txt or "Topik: Biro_Lembaga" in ch_txt:
                    rrf_score *= 2.40
                elif "Topik: Layanan_IT_PUSTIPD" in ch_txt or "Topik: Layanan_Kampus" in ch_txt:
                    rrf_score *= 0.20
            if not is_history_or_past_year and "16_riwayat_pimpinan" in self.chunks[idx]["source"]:
                # Jangan biarkan chunk riwayat periode lama membajak kueri pimpinan aktif 2026-2030
                rrf_score *= 0.10
            if not is_degree_query and not single_prodi_toks and "Topik: Gelar_Profil_Lulusan" in ch_txt:
                rrf_score *= 0.35
            if single_prodi_toks:
                ch_low = ch_txt.lower()
                if ("Topik: Gelar_Profil_Lulusan" in ch_txt or "Topik: Program_Studi" in ch_txt) and all(
                    re.search(rf"\b{re.escape(t)}\b", ch_low) for t in single_prodi_toks
                ):
                    rrf_score *= 2.30
                elif "Topik: Layanan_IT_PUSTIPD" in ch_txt or "Topik: Layanan_Digital" in ch_txt or "Topik: Beasiswa" in ch_txt:
                    rrf_score *= 0.15
            if not is_accred_query and "Topik: Akreditasi" in ch_txt:
                rrf_score *= 0.60
            elif is_accred_query and "Topik: Akreditasi" in ch_txt:
                rrf_score *= 1.85
            if re.search(r"\b(?:bib|indonesia\s+bangkit)\b", cleaned_query, re.IGNORECASE) and "indonesia bangkit" in ch_txt.splitlines()[0].lower():
                rrf_score *= 1.85
            if is_prodi_list_query and "Topik: Program_Studi" in ch_txt:
                matches_fac_unit = any(f"(Unit: {u};" in ch_txt for u in queried_fac_units)
                rrf_score *= 1.95 if matches_fac_unit else 1.30
            if prodi_role_toks and "Topik: Program_Studi" in ch_txt:
                ch_low = ch_txt.lower()
                if all(t in ch_low for t in prodi_role_toks):
                    rrf_score *= 1.50
                elif not any(t in ch_low for t in prodi_role_toks):
                    rrf_score *= 0.45
            if is_univ_grad_profile and "Topik: Profil_Lulusan" in ch_txt:
                rrf_score *= 1.45
            fused.append((idx, rrf_score))

        fused.sort(
            key=lambda item: (
                item[1],
                bm25_scores.get(item[0], 0.0),
                faiss_scores.get(item[0], 0.0),
            ),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for idx, rrf_score in fused[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.get("chunk_id", idx),
                    "source": chunk["source"],
                    "chunk_index": chunk.get("chunk_index", 0),
                    "text": chunk["text"],
                    "rrf_score": round(rrf_score, 6),
                    "faiss_rank": faiss_ranks.get(idx),
                    "bm25_rank": bm25_ranks.get(idx),
                    "faiss_score": round(faiss_scores[idx], 4)
                    if idx in faiss_scores
                    else None,
                    "bm25_score": round(bm25_scores[idx], 4)
                    if idx in bm25_scores
                    else None,
                }
            )
        return results

    def generate_from_context(
        self,
        question: str,
        context_text: str,
        max_new_tokens: int = 352,
        max_input_length: int = 768,
        source_chunks: list[str] | None = None,
        assume_grounded: bool = False,
    ) -> str:
        """Menghasilkan jawaban secara deterministik (do_sample=False) dari konteks gabungan."""
        if not context_text or not context_text.strip():
            return NO_INFO_RESPONSE

        gen_question = _normalize_question_for_generation(question)
        if not assume_grounded and not _is_grounded_in_context(gen_question, context_text, source_chunks=source_chunks):
            return NO_INFO_RESPONSE

        if self.is_mock_mode or self.model is None or self.tokenizer is None:
            return self._generate_mock_answer(
                question=gen_question,
                contexts=[{"source": "referensi", "text": context_text, "bm25_score": None}],
            )

        focused_context = _focus_context_for_query(gen_question, context_text)
        prompt = format_indot5_prompt(question=gen_question, context=focused_context)
        inputs = self.tokenizer(
            prompt,
            max_length=max_input_length,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": min(max_new_tokens, 192) if self.low_mem else max_new_tokens,
            "do_sample": False,
            "num_beams": 4,
            "length_penalty": 1.0,
            "no_repeat_ngram_size": 5,
            "early_stopping": True,
        }
        if self._extra_token_ids:
            gen_kwargs["suppress_tokens"] = self._extra_token_ids

        with self._torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        raw_answer = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        cleaned = _clean_generated_answer(raw_answer)
        verified = _verify_generated_answer(question, context_text, cleaned)
        # Fallback anti-false-refusal: jika konteks gabungan (>1 chunk) memicu penolakan padahal chunk #1
        # sendiri valid & terdukung, ulangi generasi 1x memakai chunk #1 yang lebih ringkas.
        if (
            verified == NO_INFO_RESPONSE
            and source_chunks
            and len(source_chunks) >= 2
            and _is_grounded_in_context(gen_question, source_chunks[0], source_chunks=[source_chunks[0]])
        ):
            return self.generate_from_context(
                question=question,
                context_text=source_chunks[0],
                max_new_tokens=max_new_tokens,
                max_input_length=max_input_length,
                source_chunks=[source_chunks[0]],
            )
        return _ensure_lecturer_profile_attribute(gen_question, focused_context, verified)

    def _generate_mock_answer(
        self,
        question: str,
        contexts: list[dict[str, Any]],
    ) -> str:
        """Menghasilkan jawaban ekstraktif simulasi saat bobot model Colab belum tersedia."""
        if not contexts:
            return NO_INFO_RESPONSE

        query_tokens = set(tokenize_for_bm25(question))
        raw_query_tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", question.lower())) & query_tokens
        if not query_tokens:
            return NO_INFO_RESPONSE

        idf_map: dict[str, float] = getattr(self.bm25_index, "idf", {}) or {}
        scored_sentences: list[tuple[float, int, int, str]] = []
        abbr_dot_re = re.compile(
            r"\b(Jl|Dr|Ir|Prof|Eng|Hj|KH|K\.H|Drs|Dra|No|Gn|Kec|Kel|Ph|Kom|Ag|Si|Sc|Pd|Hum|"
            r"Sos|Psi|Kes|Lc|Sp|Apt|Ak|[A-Z]|\d{1,2})\."
        )

        for ctx_rank, ctx in enumerate(contexts):
            # Pisahkan baris bullet utuh dulu agar item daftar Kaprodi/Prodi tidak terpotong di tengah gelar
            raw_sentences: list[str] = []
            for line in ctx["text"].splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                if line_s.startswith(("-", "•")):
                    raw_sentences.append(line_s)
                    continue
                masked_line = abbr_dot_re.sub(r"\1<DOT>", line_s)
                raw_sentences.extend(
                    s.replace("<DOT>", ".") for s in re.split(r"(?<=[.!?])\s+", masked_line)
                )
            for sent_idx, sent in enumerate(raw_sentences):
                sent_clean = sent.strip(" -\t")
                if len(sent_clean) < 12:
                    continue
                sent_tokens = set(tokenize_for_bm25(sent_clean))
                matched_tokens = query_tokens & sent_tokens
                if not matched_tokens:
                    continue

                # Skor berbasis IDF agar istilah spesifik (mis. FST, FEBI, SIAKAD) mendominasi
                idf_score = sum(idf_map.get(tok, 1.0) for tok in matched_tokens)
                raw_bonus = 0.4 * len(raw_query_tokens & sent_tokens)
                rank_bonus = 0.25 / (ctx_rank + 1)
                score = idf_score + raw_bonus + rank_bonus
                scored_sentences.append((score, ctx_rank, sent_idx, sent_clean))

        if not scored_sentences:
            return NO_INFO_RESPONSE

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        best_ctx_rank = scored_sentences[0][1]
        # Utamakan kalimat relevan dari chunk teratas yang sama agar konteks tetap koheren
        same_chunk_top = [s for s in scored_sentences if s[1] == best_ctx_rank][:2]
        selected = sorted(same_chunk_top, key=lambda item: item[2])
        summary = " ".join(item[3] for item in selected)
        return (
            f"{summary}\n\n"
            "_(Catatan: Jawaban simulasi dari **Mock Mode** berbasis ekstraksi konteks teratas "
            "karena model fine-tuned IndoT5 belum dimuat.)_"
        )

    def ask(
        self,
        question: str,
        top_k: int = 3,
        chat_history: list[dict[str, Any]] | None = None,
        min_faiss_only_score: float = 0.83,
    ) -> dict[str, Any]:
        """Pipeline lengkap RAG: sapaan natural, follow-up retrieval, Hybrid RRF, dan IndoT5."""
        cleaned_question = clean_text(question)
        if not cleaned_question:
            return {
                "answer": "Silakan masukkan pertanyaan seputar UINSA Surabaya.",
                "sources": [],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }

        chitchat_reply = _handle_chitchat(cleaned_question)
        if chitchat_reply is not None:
            return {
                "answer": chitchat_reply,
                "sources": [],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }

        retrieval_query = _enrich_followup_query(cleaned_question, chat_history)
        leadership = _answer_leadership_query(retrieval_query, self.chunks)
        if leadership is not None:
            return {
                "answer": leadership[0],
                "sources": [{**c, "rrf_score": 0.0} for c in leadership[1]],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }
        accred = _answer_accreditation_query(retrieval_query, self.chunks)
        if accred is not None:
            return {
                "answer": accred[0],
                "sources": [{**c, "rrf_score": 0.0} for c in accred[1]],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }
        prodi_info = _answer_prodi_overview_query(retrieval_query, self.chunks)
        if prodi_info is not None:
            return {
                "answer": prodi_info[0],
                "sources": [{**c, "rrf_score": 0.0} for c in prodi_info[1]],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }
        ukt_info = _answer_ukt_query(retrieval_query, self.chunks)
        if ukt_info is not None:
            return {
                "answer": ukt_info[0],
                "sources": [{**c, "rrf_score": 0.0} for c in ukt_info[1]],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }
        profile_info = _answer_uinsa_profile_query(retrieval_query, self.chunks)
        if profile_info is not None:
            return {
                "answer": profile_info[0],
                "sources": [{**c, "rrf_score": 0.0} for c in profile_info[1]],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }
        sources = self.retrieve(retrieval_query, top_k=top_k)
        if not sources:
            return {
                "answer": NO_INFO_RESPONSE,
                "sources": [],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }

        # Guard anti-halusinasi: jika tidak ada kecocokan leksikal BM25 sama sekali
        # dan skor semantik FAISS sangat rendah, hentikan sebelum memanggil model generatif.
        has_bm25_hit = any(src.get("bm25_score") is not None for src in sources)
        max_faiss = max(
            (src["faiss_score"] for src in sources if src.get("faiss_score") is not None),
            default=None,
        )
        if not has_bm25_hit and max_faiss is not None and max_faiss < min_faiss_only_score:
            return {
                "answer": NO_INFO_RESPONSE,
                "sources": [],
                "is_mock_mode": self.is_mock_mode,
                "retriever_mode": self.retriever_mode,
            }

        # Saring chunk ekor yang tidak relevan (tidak punya hit BM25 & jauh di bawah skor FAISS teratas)
        is_hist_ask = bool(_HISTORY_Q_RE.search(retrieval_query)) or any(
            int(y) < 2026 for y in re.findall(r"\b(19\d{2}|20\d{2})\b", retrieval_query)
        )
        filtered_sources = [sources[0]]
        top_bm25 = sources[0].get("bm25_score") or 0.0
        for src in sources[1:]:
            if not is_hist_ask and "16_riwayat_pimpinan" in src["source"] and "16_riwayat_pimpinan" not in sources[0]["source"]:
                continue
            if not is_hist_ask and "Daftar Lengkap Rektor" in src["text"] and "Topik: Rektorat" in sources[0]["text"]:
                continue
            b_score = src.get("bm25_score") or 0.0
            f_score = src.get("faiss_score")
            has_strong_bm25 = b_score > 0.0 and (top_bm25 <= 0.0 or b_score >= top_bm25 * 0.35)
            has_strong_faiss = (
                f_score is not None
                and max_faiss is not None
                and f_score >= max_faiss - 0.03
            )
            if has_strong_bm25 or has_strong_faiss:
                filtered_sources.append(src)

        # Gunakan retrieval_query yang sudah diperkaya hanya bila _enrich_followup_query memang mendeteksi follow-up
        gen_q = retrieval_query if retrieval_query != cleaned_question else cleaned_question
        chunk_texts = [src["text"] for src in filtered_sources]
        combined_context = "\n\n".join(chunk_texts)
        is_grounded = _is_grounded_in_context(
            _normalize_question_for_generation(gen_q),
            combined_context,
            source_chunks=chunk_texts,
        )

        if not is_grounded:
            answer = NO_INFO_RESPONSE
        elif self.is_mock_mode:
            answer = self._generate_mock_answer(gen_q, filtered_sources)
        else:
            complete_list_answer = _format_complete_structured_list(gen_q, filtered_sources)
            if complete_list_answer is not None:
                answer = complete_list_answer
            else:
                answer = self.generate_from_context(
                    question=gen_q,
                    context_text=combined_context,
                    source_chunks=chunk_texts,
                    assume_grounded=True,
                )

        return {
            "answer": answer,
            "sources": filtered_sources,
            "is_mock_mode": self.is_mock_mode,
            "retriever_mode": self.retriever_mode,
        }
