"""Tes regresi cepat untuk grounding guard, multi-turn follow-up, typo, dan normalisasi RAG."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_engine import (
    _clean_generated_answer,
    _enrich_followup_query,
    _focus_context_for_query,
    _is_grounded_in_context,
    _normalize_question_for_generation,
)
from src.text_utils import NO_INFO_RESPONSE, tokenize_for_bm25


def run_all_tests() -> None:
    # 1. Multi-turn: kueri singkat mandiri tidak boleh tercemar riwayat sebelumnya
    hist = [{"role": "user", "content": "Siapa Dekan FST UINSA?"}]
    assert _enrich_followup_query("kaprodi data sains", hist) == "kaprodi data sains"
    assert _enrich_followup_query("sekretaris prodi sistem informasi", hist) == "sekretaris prodi sistem informasi"
    assert _enrich_followup_query("wisuda uinsa", hist) == "wisuda uinsa"
    assert _enrich_followup_query("kalau FEBI?", hist) == "Siapa Dekan FEBI UINSA?"
    assert _enrich_followup_query("alamatnya dimana?", hist) == "Siapa Dekan FST UINSA alamatnya dimana?"

    # 2. Typo & sejarah berdiri ('beridinya' -> 'berdiri', 'tanggal lahir')
    bm25_typo = tokenize_for_bm25("kapan beridinya uinsa")
    assert "berdiri" in bm25_typo and "dies" in bm25_typo, f"Typo tidak ternormalisasi: {bm25_typo}"
    assert "berdiri" in _normalize_question_for_generation("kapan beridinya uinsa").lower()

    # 3. Penyeimbang tanda kurung tutup yang terpotong (kasus Wakil Rektor III)
    broken_wr = "UINSA terdiri atas WR I, WR II, dan Wakil Rektor III (Dr. H. Moh. Syaeful Bahar, S.Ag., M.Si."
    fixed_wr = _clean_generated_answer(broken_wr)
    assert fixed_wr.count("(") == fixed_wr.count(")"), f"Kurung belum seimbang: {fixed_wr}"

    # 4. Grounding guard menolak Sekprodi / Tanggal Lahir jika konteks sama sekali tidak memuatnya
    siakad_ctx = "SIAKAD (Sistem Informasi Akademik) digunakan mahasiswa untuk pengisian KRS dan KHS."
    assert not _is_grounded_in_context("sekretaris prodi sistem informasi uinsa", siakad_ctx)
    assert not _is_grounded_in_context(
        "sekretaris prodi teknik elektro uinsa",
        "7. Program Studi, Kaprodi, dan Sekprodi FST: S1 Sistem Informasi Sekprodi Khalid, M.Kom.; S1 Teknik Sipil.",
    )
    dekan_ctx = "Dekan FST UINSA periode 2026-2030 adalah Prof. Dr. Hj. Evi Fatimatur Rusydiyah, M.Ag."
    assert not _is_grounded_in_context("tanggal lahir fst uinsa", dekan_ctx)
    assert not _is_grounded_in_context("Siapa presiden Amerika Serikat tahun 2030?", "Peraturan Presiden No. 65 Tahun 2013.")
    assert not _is_grounded_in_context("siapa rektor its surabaya", "Rektor UINSA Surabaya adalah Prof. Dr. Masdar Hilmy.")
    assert not _is_grounded_in_context("nomor wa pribadi rektor uinsa", "PPID UINSA memiliki nomor WhatsApp aktif +62 811-3060-117.")
    assert not _is_grounded_in_context("berapa rupiah nominal ukt golongan 4 prodi sistem informasi uinsa", "UKT 1 sebesar Rp0-Rp400.000 per semester.")
    assert _is_grounded_in_context("biaya kuliah kedokteran uinsa", "Fakultas Kedokteran (FK) UINSA ditetapkan sebesar Rp37.700.000 per semester.")
    assert not _is_grounded_in_context("profil lulusan uinsa", "Syarat pendaftar S1: lulusan SMA, MA, SMK, sederajat.")
    assert not _is_grounded_in_context("gelar lulusan sistem informasi", "S1 Sistem Informasi - Kaprodi: Mujib Ridwan, S.Kom., M.T.")
    assert not _is_grounded_in_context("gelar lulusan teknik elektro uinsa", "S1 Teknik Lingkungan - Gelar: S.T. (Sarjana Teknik).")
    assert not _is_grounded_in_context("akreditasi s1 farmasi uinsa", "S1 Sistem Informasi terakreditasi Baik Sekali; S1 Biologi Unggul.")
    assert _is_grounded_in_context("Apa informasi dan ketentuan mengenai profil lulusan UINSA?", "Profil lulusan UINSA diarahkan membentuk karakter Ulul Albab Smart, Pious, and Honorable.")
    assert "fakultas sains dan teknologi" in _normalize_question_for_generation("prodi di fakultas saintek").lower()
    assert "fst" in tokenize_for_bm25("prodi di fakultas saintek")

    # 5. Bullet focuser menyaring tepat 1 baris Kaprodi/Sekprodi + mempertahankan (Unit:; Topik:)
    fst_ctx = (
        "7. Program Studi, Kaprodi, dan Sekprodi FST\n"
        "(Unit: FST; Topik: Program_Studi)\n"
        "* S1 Sistem Informasi - Kaprodi: Mujib Ridwan, S.Kom., M.T.; Sekprodi: Khalid, M.Kom.\n"
        "* S1 Arsitektur - Kaprodi: Dr. Rita Ernawati, M.T.; Sekprodi: Arfiani Syari'ah, M.T.\n"
        "* S2 Magister Sains Data - Kaprodi: Dr. Eng. Anang Kunaefi, S.Kom., M.Kom.; Sekprodi: Mujib Ridwan, S.Kom., M.T."
    )
    focused_si = _focus_context_for_query("Siapa sekretaris prodi Sistem Informasi?", fst_ctx)
    assert "(Unit: FST; Topik: Program_Studi)" in focused_si, f"Missing (Unit:) in focused context: {focused_si}"
    assert "\n- S1 Sistem Informasi" in focused_si, f"Bullet not normalized to '-': {focused_si}"
    assert "Khalid, M.Kom." in focused_si and "Arsitektur" not in focused_si
    assert NO_INFO_RESPONSE.startswith("Informasi tidak tersedia")

    # 6. Fokus konteks profil lulusan universitas tidak boleh terpotong menjadi 1 prodi FST karena kata 'informasi'
    univ_plus_fst = (
        "1. Profil Lulusan Universitas UINSA Surabaya (Integrated Twin Towers)\n"
        "(Unit: Universitas; Topik: Profil_Lulusan)\n"
        "Profil lulusan UINSA diarahkan membentuk karakter Ulul Albab Smart, Pious, and Honorable.\n"
        "2. Gelar Akademik FST\n"
        "(Unit: FST; Topik: Gelar_Profil_Lulusan)\n"
        "- S1 Sistem Informasi - Gelar: S.Kom. (Sarjana Komputer); Profil Lulusan: ahli IT GRC.\n"
        "- S1 Teknik Lingkungan - Gelar: S.T. (Sarjana Teknik); Profil Lulusan: ahli lingkungan."
    )
    focused_univ = _focus_context_for_query("Apa informasi dan ketentuan mengenai profil lulusan UINSA?", univ_plus_fst)
    assert "Smart, Pious, and Honorable" in focused_univ, f"Profil lulusan universitas terbuang: {focused_univ}"
    focused_si_deg = _focus_context_for_query("gelar lulusan sistem informasi", univ_plus_fst.split("2. Gelar", 1)[1])
    assert "S.Kom." in focused_si_deg and "Teknik Lingkungan" not in focused_si_deg


if __name__ == "__main__":
    run_all_tests()
    print("ALL RAG GUARD REGRESSION TESTS PASSED!")
