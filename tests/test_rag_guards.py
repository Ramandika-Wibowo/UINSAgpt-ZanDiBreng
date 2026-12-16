"""Tes regresi cepat untuk grounding guard, multi-turn follow-up, typo, dan normalisasi RAG."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_engine import (
    _answer_accreditation_query,
    _answer_leadership_query,
    _answer_prodi_overview_query,
    _answer_uinsa_profile_query,
    _answer_ukt_query,
    _clean_generated_answer,
    _enrich_followup_query,
    _extract_model_zip,
    _focus_context_for_query,
    _format_complete_structured_list,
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

    # 7. V13 Guards: Ketua Lab (Kalab), Riwayat Pendidikan Dosen ('lulusan <nama>'), & Daftar Dosen Jamak
    assert "kepala laboratorium" in _normalize_question_for_generation("ketua lab sains dan teknologi").lower()
    assert "daftar dosen prodi" in _normalize_question_for_generation("siapa saja dosen sistem informasi uinsa").lower()
    assert "riwayat pendidikan" in _normalize_question_for_generation("lulusan bayu adhi nugroho").lower()

    # Guard wajib menolak Ketua Lab bila konteks hanya berisi daftar Kaprodi/Sekprodi (anti-halusinasi Khalid, M.Kom.)
    assert not _is_grounded_in_context("Siapa Kepala Laboratorium Fakultas Sains dan Teknologi?", fst_ctx)
    kalab_ctx = (
        "12. Daftar Lengkap 9 Kepala Laboratorium (Kalab) Fakultas UINSA Periode 2026-2030\n"
        "(Unit: Universitas; Topik: Kepala_Laboratorium)\n"
        "- Kepala Laboratorium Fakultas Sains dan Teknologi (FST / Saintek): Yuanita Rachmawati, M.Sc.\n"
        "- Kepala Laboratorium Fakultas Ilmu Sosial dan Politik (FISIP): Dr. Zudan Rosyidi, S.S., M.A."
    )
    assert _is_grounded_in_context("Siapa Kepala Laboratorium Fakultas Sains dan Teknologi?", kalab_ctx)
    assert not _is_grounded_in_context("Siapa Kepala Laboratorium Fakultas Kedokteran (FK)?", kalab_ctx)
    focused_kalab = _focus_context_for_query("ketua lab sains dan teknologi", kalab_ctx)
    assert "Yuanita Rachmawati" in focused_kalab and "Zudan Rosyidi" not in focused_kalab

    # Guard wajib menolak 'lulusan bayu adhi nugroho' bila konteks hanya daftar nama dosen tanpa Riwayat Pendidikan
    dosen_list_ctx = (
        "11. Daftar Dosen Prodi S1 Sistem Informasi (FST)\n"
        "(Unit: FST; Topik: Direktori_Dosen)\n"
        "Dosen tetap pada Prodi S1 Sistem Informasi (FST) meliputi: Faris Mushlihul Amin, M.Kom.; Bayu Adhi Nugroho, M.Kom., Ph.D."
    )
    assert not _is_grounded_in_context("Bagaimana riwayat pendidikan (lulusan) bayu adhi nugroho?", dosen_list_ctx)
    prof_ctx = (
        "1. Profil Riwayat Pendidikan dan Spesialisasi Dosen FST UINSA (Bagian 1)\n"
        "(Unit: FST; Topik: Profil_Dosen)\n"
        "- Yuanita Rachmawati, M.Sc. (Prodi: Biologi; Jabatan: Lektor) - Riwayat Pendidikan (Lulusan): S2 - Universitas Gadjah Mada; S1 - Universitas Negeri Surabaya; Spesialisasi Keilmuan: Genetika dan Biologi Molekular.\n"
        "- Yunita Ardilla, S.Kom., M.MT (Prodi: Sistem Informasi) - Riwayat Pendidikan (Lulusan): S1 Teknik Informatika ITS; S2 Manajemen Teknologi Informasi ITS."
    )
    assert _is_grounded_in_context("Bagaimana riwayat pendidikan (lulusan) yuanita rachmawati?", prof_ctx)
    assert not _is_grounded_in_context("Bagaimana riwayat pendidikan (lulusan) bayu adhi nugroho?", prof_ctx)
    focused_prof = _focus_context_for_query("lulusan yuanita rachmawati", prof_ctx)
    assert "Universitas Gadjah Mada" in focused_prof and "Yunita Ardilla" not in focused_prof

    # 8. Jawaban daftar lengkap tidak boleh terpotong ('daftar dosen prodi sistem informasi', 'daftar kalab', 'prodi fst')
    full_si_ans = _format_complete_structured_list("daftar dosen prodi sistem informasi", [{"text": dosen_list_ctx}])
    assert full_si_ans is not None and "Faris Mushlihul Amin" in full_si_ans and "Bayu Adhi Nugroho" in full_si_ans
    full_kalab_ans = _format_complete_structured_list("siapa saja kepala laboratorium uinsa", [{"text": kalab_ctx}])
    assert full_kalab_ans is not None and "Yuanita Rachmawati" in full_kalab_ans and "Zudan Rosyidi" in full_kalab_ans
    full_prodi_ans = _format_complete_structured_list("prodi fst", [{"text": fst_ctx}])
    assert full_prodi_ans is not None and "S1 Sistem Informasi" in full_prodi_ans and "S2 Magister Sains Data" in full_prodi_ans

    # 9. V14 Revisi Guards: syari'ah apostrophe normalization, SKEK anchor, & anti-hijack judul direktori dosen
    assert "syariah" in tokenize_for_bm25("daftar dosen hukum ekonomi syari'ah")
    assert not _is_grounded_in_context("apa itu skek uinsa", siakad_ctx)
    assert _is_grounded_in_context("apa itu skek uinsa", "SKEK (Satuan Kredit Ekstrakurikuler) wajib minimal 60 poin untuk wisuda S1 UINSA.")
    ars_ctx = (
        "12. Daftar Dosen Prodi S1 Arsitektur (FST)\n"
        "(Unit: FST; Topik: Direktori_Dosen)\n"
        "Dosen tetap pada Prodi S1 Arsitektur (FST) meliputi: Arfiani Syari'ah, MT; Dr. Rita Ernawati, MT."
    )
    assert _format_complete_structured_list("daftar dosen hukum ekonomi syari'ah", [{"text": ars_ctx}]) is None

    # 10. Jawaban ekstraktif riwayat pimpinan (Rektor per tahun, daftar Rektor, Dekanat, riwayat Kaprodi)
    lead_chunks = [
        {"text": "2. Daftar Lengkap Rektor IAIN dan UIN Sunan Ampel Surabaya dari Masa ke Masa (1965-2030)\n"
                  "(Unit: Universitas; Topik: Profil_Sejarah)\n"
                  "Berdasarkan arsip, daftar lengkap Rektor adalah: (1) Prof. A (1965-1972); "
                  "(2) Prof. Masdar Hilmy (2018-2022); (3) Prof. Akh. Muzakki (2022-2026); serta (4) Prof. Dr. Masdar Hilmy (periode 2026-2030)."},
        {"text": "1. Pimpinan Rektorat UINSA Periode 2026-2030\n(Unit: Universitas; Topik: Rektorat)\n"
                  "- Wakil Rektor I: Prof. Dr. H. Achmad Zaini, M.A."},
        {"text": "6. Dekanat Fakultas Sains dan Teknologi (FST)\n(Unit: FST; Topik: Dekanat)\n"
                  "- Dekan FST: Prof. Evi\n- Wakil Dekan I: Dr. Hanif\n- Wakil Dekan I: Dr. Hanif"},
        {"text": "7. Program Studi FST\n(Unit: FST; Topik: Program_Studi)\n"
                  "- S1 Teknik Lingkungan - Kaprodi: Dr. Rhenny (sebelumnya Ir. Shinfi)."},
    ]
    ans, _ = _answer_leadership_query("siapa rektor uinsa 2023", lead_chunks)
    assert "Muzakki" in ans and "Hilmy" not in ans, ans
    ans, _ = _answer_leadership_query("daftar rektor uinsa", lead_chunks)
    assert "4 Rektor" in ans and "Muzakki" in ans, ans
    ans, used = _answer_leadership_query("siapa saja yang pernah menjabat sebagai rektor dan wakil rektor uinsa", lead_chunks)
    assert "Achmad Zaini" in ans and "Catatan" in ans and len(used) == 2, ans
    ans, _ = _answer_leadership_query("daftar dekan sains dan teknologi", lead_chunks)
    assert "Prof. Evi" in ans and ans.count("Dr. Hanif") == 1, ans
    ans, _ = _answer_leadership_query("siapa saja yang pernah menjabat kaprodi dan sekretaris program studi teknik lingkungan", lead_chunks)
    assert "Shinfi" in ans and "Sekretaris Prodi" in ans, ans
    # Kueri jabatan biasa tetap lewat pipeline RAG + IndoT5
    assert _answer_leadership_query("siapa dekan fst", lead_chunks) is None
    assert _answer_leadership_query("siapa rektor uinsa", lead_chunks) is None

    # 11. Jawaban presisi & fokus konteks Akreditasi per prodi / fakultas / institusi
    acc_chunks = [
        {"text": "1. Status Akreditasi Institusi UINSA dan Akreditasi Program Studi Fakultas Sains dan Teknologi (FST)\n"
                  "(Unit: FST; Topik: Akreditasi)\n"
                  "UIN Sunan Ampel (UINSA) Surabaya meraih peringkat Akreditasi Institusi Unggul.\n"
                  "- S1 Sistem Informasi (FST) - Akreditasi: Baik Sekali (Lembaga: LAM Infokom; No. SK: 129/SK/LAM-INFOKOM/Ak/S/VIII/2025; berlaku hingga 11 Agustus 2030).\n"
                  "- S1 Teknik Lingkungan (FST) - Akreditasi: Unggul.\n"
                  "- S1 Biologi (FST) - Akreditasi: Unggul."},
        {"text": "2. Status Akreditasi Resmi Program Studi FTK (FTIK), FUF, dan FAHUM UINSA Surabaya\n"
                  "(Unit: Universitas; Topik: Akreditasi)\n"
                  "- S1 Pendidikan Bahasa Inggris / PBI (FTK) - Akreditasi: Unggul (Lembaga: LAMDIK; No. SK: 2589/SK/LAMDIK/Ak/S/XII/2025; berlaku hingga 29 Desember 2030).\n"
                  "- S1 Pendidikan Agama Islam / PAI (FTK) - Akreditasi: Unggul (LAMDIK)."},
    ]
    ans, _ = _answer_accreditation_query("akreditasi sistem informasi uinsa", acc_chunks)
    assert "Baik Sekali" in ans and "LAM Infokom" in ans and "Biologi" not in ans, ans
    ans, _ = _answer_accreditation_query("akreditasi pendidikan bahasa inggris uinsa", acc_chunks)
    assert "Unggul" in ans and "LAMDIK" in ans and "2589" in ans and "Biologi" not in ans, ans
    ans, _ = _answer_accreditation_query("akreditasi uinsa", acc_chunks)
    assert "Institusi Unggul" in ans and "1877" in ans, ans
    # Prodi fiktif atau nomor SK yang tidak tercantum wajib mengembalikan None (fallback ke guard penolakan)
    assert _answer_accreditation_query("akreditasi teknik mesin uinsa", acc_chunks) is None
    assert _answer_accreditation_query("nomor sk akreditasi s1 biologi uinsa", acc_chunks) is None
    # Fokus konteks akreditasi menyaring tepat 1 bullet target
    focused_acc = _focus_context_for_query("akreditasi sistem informasi uinsa", acc_chunks[0]["text"])
    assert "Sistem Informasi" in focused_acc and "Biologi" not in focused_acc, focused_acc

    # 12. Normalisasi & fokus konteks pimpinan UPT/PUSTIPD + proteksi retrieval pimpinan aktif vs 16_riwayat
    assert _normalize_question_for_generation("ketua pustipd uinsa") == "Siapa Kepala PUSTIPD UINSA?"
    upt_ctx = (
        "4. Unit Pelaksana Teknis (UPT) dan Pusat Layanan Strategis\n"
        "(Unit: Universitas; Topik: UPT_Pusat)\n"
        "- Pusat Pengembangan Bahasa (P2B): Dipimpin oleh Kepala P2B Mohamad Budiono, S.Ag., M.Pd.I.\n"
        "- Pusat Sistem Teknologi Informasi dan Pangkalan Data (PUSTIPD): Dipimpin oleh Kepala PUSTIPD Dr. Achmad Teguh Wibowo, M.T.\n"
        "- International Office (IO): Dipimpin oleh Dr. Nabiela Naily."
    )
    focused_upt = _focus_context_for_query("Siapa Kepala PUSTIPD UINSA?", upt_ctx)
    assert "Achmad Teguh Wibowo" in focused_upt and "Mohamad Budiono" not in focused_upt, focused_upt

    # Pastikan retrieval pimpinan aktif tidak dibajak 16_riwayat_pimpinan, ketua pustipd memilih UPT_Pusat,
    # dan Mock Mode tetap menerapkan grounding guard anti-halusinasi
    from rank_bm25 import BM25Okapi
    from src.rag_engine import UinsaGPTEngine
    eng_lite = UinsaGPTEngine.__new__(UinsaGPTEngine)
    eng_lite.rrf_k = 5
    eng_lite.faiss_index = None
    eng_lite.embedder = None
    eng_lite.is_mock_mode = True
    eng_lite.retriever_mode = "bm25_chunks"
    eng_lite.chunks = [
        {"chunk_id": 0, "source": "02_rektorat_biro_lembaga_upt_uinsa.txt", "chunk_index": 0,
         "text": "1. Pimpinan Rektorat UINSA Periode 2026-2030\n(Unit: Universitas; Topik: Rektorat)\nRektor UINSA periode 2026-2030 adalah Prof. Dr. Masdar Hilmy.",
         "normalized_text": "Pimpinan Rektorat UINSA Periode 2026-2030 Rektor UINSA Prof Masdar Hilmy"},
        {"chunk_id": 1, "source": "16_riwayat_pimpinan_periode_sebelumnya_uinsa.txt", "chunk_index": 0,
         "text": "1. Riwayat Wakil Rektor UINSA\n(Unit: Universitas; Topik: Rektorat)\nRiwayat Rektor dan Wakil Rektor 2018-2030.",
         "normalized_text": "Riwayat Wakil Rektor UINSA Rektor Wakil Rektor 2018 2022 2026 2030"},
        {"chunk_id": 2, "source": "14_layanan_it_pustipd_skek_skpi_kemahasiswaan_uinsa.txt", "chunk_index": 2,
         "text": "3. Layanan IT PUSTIPD: Reset Kata Sandi\n(Unit: Universitas; Topik: Layanan_IT_PUSTIPD)\nPUSTIPD PUSTIPD reset password email PUSTIPD.",
         "normalized_text": "Layanan IT PUSTIPD Reset Kata Sandi PUSTIPD PUSTIPD reset password email PUSTIPD"},
        {"chunk_id": 3, "source": "02_rektorat_biro_lembaga_upt_uinsa.txt", "chunk_index": 3,
         "text": "4. Unit Pelaksana Teknis (UPT)\n(Unit: Universitas; Topik: UPT_Pusat)\n- PUSTIPD: Dipimpin oleh Kepala PUSTIPD Dr. Achmad Teguh Wibowo, M.T.",
         "normalized_text": "Unit Pelaksana Teknis UPT PUSTIPD Kepala PUSTIPD Dr Achmad Teguh Wibowo"},
        {"chunk_id": 4, "source": "12_akreditasi_beasiswa_layanan_kampus_uinsa.txt", "chunk_index": 0,
         "text": "1. Status Akreditasi FST\n(Unit: FST; Topik: Akreditasi)\n- S1 Teknik Lingkungan (FST) - Akreditasi: Unggul.",
         "normalized_text": "Status Akreditasi FST S1 Teknik Lingkungan Akreditasi Unggul"},
    ]
    eng_lite.bm25_index = BM25Okapi([tokenize_for_bm25(c["normalized_text"]) for c in eng_lite.chunks])
    r_rek = eng_lite.retrieve("siapa rektor uinsa", top_k=2)
    assert r_rek[0]["source"].startswith("02_"), r_rek
    r_pus = eng_lite.retrieve("ketua pustipd uinsa", top_k=2)
    assert r_pus[0]["source"].startswith("02_") and r_pus[0]["chunk_index"] == 3, r_pus
    # Mock Mode wajib menolak prodi fiktif (sebelumnya melewati _is_grounded_in_context)
    assert eng_lite.ask("akreditasi teknik mesin uinsa", top_k=2)["answer"] == NO_INFO_RESPONSE

    # 13. Ringkasan 1 prodi spesifik ('prodi sistem informasi uinsa', 'apa itu prodi matematika/teknik lingkungan')
    prodi_chunks = [
        {"text": "7. Program Studi, Kaprodi, dan Sekprodi Fakultas Sains dan Teknologi (FST)\n(Unit: FST; Topik: Program_Studi)\n"
                 "- S1 Sistem Informasi - Kaprodi: Mujib Ridwan, S.Kom., M.T.; Sekprodi: Khalid, M.Kom.\n"
                 "- S1 Matematika - Kaprodi: Putroue Keumala Intan, M.Si.; Sekprodi: Nurissaidah Ulinnuha, M.Kom.\n"
                 "- S1 Teknik Lingkungan - Kaprodi: Dr. Rhenny Ratnawati, S.T., M.T.; Sekprodi: Ir. Sulistiya Nengse, S.T., M.T."},
        {"text": "2. Gelar Akademik dan Profil Lulusan FST\n(Unit: FST; Topik: Gelar_Profil_Lulusan)\n"
                 "- S1 Sistem Informasi - Gelar: S.Kom.; Profil Lulusan: ahli IT GRC dan analis sistem.\n"
                 "- S1 Matematika - Gelar: S.Si.; Profil Lulusan: ahli matematika terapan dan komputasi.\n"
                 "- S1 Teknik Lingkungan - Gelar: S.T.; Profil Lulusan: konsultan pengelolaan lingkungan."},
        {"text": "1. Akreditasi FST\n(Unit: FST; Topik: Akreditasi)\n"
                 "- S1 Sistem Informasi (FST) - Akreditasi: Baik Sekali (LAM Infokom).\n"
                 "- S1 Matematika (FST) - Akreditasi: Unggul.\n"
                 "- S1 Teknik Lingkungan (FST) - Akreditasi: Unggul."},
    ]
    ans_si, _ = _answer_prodi_overview_query("prodi sistem informasi uinsa", prodi_chunks)
    assert "Mujib Ridwan" in ans_si and "S.Kom." in ans_si and "Baik Sekali" in ans_si, ans_si
    ans_mat, _ = _answer_prodi_overview_query("Apa itu prodi matematika uinsa", prodi_chunks)
    assert "Putroue Keumala Intan" in ans_mat and "matematika terapan" in ans_mat and "Unggul" in ans_mat, ans_mat
    ans_tl, _ = _answer_prodi_overview_query("apa itu prodi teknik lingkungan uinsa", prodi_chunks)
    assert "Rhenny Ratnawati" in ans_tl and "pengelolaan lingkungan" in ans_tl and "Mujib Ridwan" not in ans_tl, ans_tl
    assert _answer_prodi_overview_query("apa itu prodi teknik mesin uinsa", prodi_chunks)[0] == NO_INFO_RESPONSE
    assert _answer_prodi_overview_query("prodi di kampus 2 uinsa", prodi_chunks) is None
    assert _answer_prodi_overview_query("prodi fst", prodi_chunks) is None
    # _format_complete_structured_list tidak boleh mencetak daftar semua prodi FST untuk kueri 1 prodi spesifik
    assert _format_complete_structured_list("apa itu prodi teknik lingkungan uinsa", [prodi_chunks[0]]) is None
    assert _format_complete_structured_list("prodi fst", [prodi_chunks[0]]) is not None

    # 14. Definisi unit/lembaga (LP2M/typo IP2M, PUSTIPD) & rincian UKT per fakultas/prodi (Doc 17)
    unit_chunks = [
        {"text": "3. Lembaga Universitas dan Satuan Pengawas Internal (LPM, LP2M, dan SPI)\n(Unit: Universitas; Topik: Biro_Lembaga)\n"
                 "- Lembaga Penelitian dan Pengabdian kepada Masyarakat (LP2M / LPPM): Dipimpin oleh Ketua LP2M Prof. Dr. Kusaeri, M.Pd., bertugas mengelola riset dosen-mahasiswa, publikasi ilmiah, Kuliah Kerja Nyata (KKN), serta pemberdayaan masyarakat berbasis riset.\n"
                 "- Satuan Pengawas Internal (SPI): Dipimpin oleh Kepala SPI Ahmad Yusuf, M.Kom., bertugas menyelenggarakan pengawasan intern."},
        {"text": "4. Unit Pelaksana Teknis (UPT) dan Pusat Layanan Strategis\n(Unit: Universitas; Topik: UPT_Pusat)\n"
                 "- Pusat Sistem Teknologi Informasi dan Pangkalan Data (PUSTIPD): Dipimpin oleh Kepala PUSTIPD Dr. Achmad Teguh Wibowo, M.T., mengelola infrastruktur IT, jaringan kampus, keamanan siber, dan sistem informasi terintegrasi UINSA."},
    ]
    ans_ip2m, _ = _answer_leadership_query("APA ITU IP2M", unit_chunks)
    assert "Prof. Dr. Kusaeri" in ans_ip2m and "riset" in ans_ip2m and "KKN" in ans_ip2m and "Ahmad Yusuf" not in ans_ip2m, ans_ip2m
    ans_lp2m, _ = _answer_leadership_query("apa itu lp2m?", unit_chunks)
    assert "Prof. Dr. Kusaeri" in ans_lp2m and "riset" in ans_lp2m and "Ahmad Yusuf" not in ans_lp2m, ans_lp2m
    ans_pus, _ = _answer_leadership_query("apa itu pustipd uinsa", unit_chunks)
    assert "Achmad Teguh Wibowo" in ans_pus and "infrastruktur IT" in ans_pus and "Lupa Password" not in ans_pus, ans_pus
    # Kueri layanan/password PUSTIPD wajib dikembalikan ke pipeline Doc 14 (None)
    assert _answer_leadership_query("lupa password email pustipd uinsa", unit_chunks) is None

    ukt_chunks = [
        {"text": "1. Struktur Umum Kelompok UKT (Golongan 1-7) dan Kebijakan Bebas Uang Pangkal UINSA Surabaya\n(Unit: Universitas; Topik: UKT_Fakultas)\n"
                 "- Kelompok 1: Rp400.000 per semester.\n"
                 "- Kelompok 7: kisaran Rp6.500.000 hingga Rp10.800.000 per semester."},
        {"text": "2. Rincian Kisaran Nominal UKT Fakultas Saintek..FEBI\n(Unit: Universitas; Topik: UKT_Fakultas)\n"
                 "- Fakultas Sains dan Teknologi (FST / Saintek - S1 Sistem Informasi, Teknik Lingkungan, Teknik Sipil, Arsitektur, Biologi, Matematika, Ilmu Kelautan): Kelompok 1 Rp400.000; Kelompok 2 kisaran Rp1.800.000-Rp1.900.000; Kelompok 4 kisaran Rp5.400.000; Kelompok 7 kisaran Rp9.000.000-Rp10.500.000 per semester."},
        {"text": "3. Rincian Kisaran Nominal UKT Fakultas Dakwah..FK\n(Unit: Universitas; Topik: UKT_Fakultas)\n"
                 "- Fakultas Psikologi dan Kesehatan (FPK - S1 Psikologi dan S1 Gizi): Kelompok 1 Rp400.000 hingga Kelompok 7 kisaran Rp8.100.000 untuk S1 Psikologi dan hingga Rp10.500.000 untuk S1 Gizi per semester.\n"
                 "- Fakultas Kedokteran (FK - S1 Kedokteran & Profesi Dokter): Tarif UKT flat sebesar Rp37.700.000 per semester tanpa Uang Pangkal / IPI / SPI."},
    ]
    for q_fst in ("nominal UKT Fakultas Sains dan teknologi", "UKT Fakultas Sains dan teknologi", "biaya ukt fst", "ukt sistem informasi uinsa"):
        ans_u, _ = _answer_ukt_query(q_fst, ukt_chunks)
        assert "Rp400.000" in ans_u and "Rp9.000.000-Rp10.500.000" in ans_u and "IPI / SPI" in ans_u, f"{q_fst} -> {ans_u}"
    ans_psi, _ = _answer_ukt_query("ukt psikologi uinsa", ukt_chunks)
    assert "Rp8.100.000" in ans_psi, ans_psi
    ans_fk, _ = _answer_ukt_query("ukt kedokteran uinsa", ukt_chunks)
    assert "Rp37.700.000" in ans_fk, ans_fk
    ans_all, used_all = _answer_ukt_query("daftar ukt per fakultas uinsa", ukt_chunks)
    assert "Fakultas Sains dan Teknologi" in ans_all and "Fakultas Kedokteran" in ans_all and len(used_all) == 2, ans_all
    ans_gen, _ = _answer_ukt_query("berapa biaya ukt mahasiswa baru uinsa sekarang", ukt_chunks)
    assert "Kelompok 1" in ans_gen and "Kelompok 7" in ans_gen, ans_gen
    assert _answer_ukt_query("ukt teknik mesin uinsa", ukt_chunks)[0] == NO_INFO_RESPONSE
    ukt_chunks.append(
        {"text": "3. Sistem UKT dan Tarisa\n(Unit: Universitas; Topik: UKT_Tarisa)\n"
                 "- Bebas Uang Pangkal / IPI / SPI: TIDAK ADA uang pangkal, IPI, SPI, ataupun uang gedung di UINSA.\n"
                 "- Bank Mitra Resmi: Pembayaran memakai Virtual Account melalui Bank BTN, BJS, dan BSI.\n"
                 "- Alur Pembayaran UKT via Tarisa: Login dengan NIM di tarisa.uinsa.ac.id lalu Buat Tagihan."}
    )
    ans_tar, _ = _answer_ukt_query("Bagaimana cara bayar UKT lewat Tarisa dan apakah ada IPI/SPI?", ukt_chunks)
    assert "TIDAK ADA" in ans_tar and "tarisa.uinsa.ac.id" in ans_tar and "BTN" in ans_tar, ans_tar
    assert _answer_ukt_query("bagaimana alur daftar ulang pmb dan berkas ukt uinsa?", ukt_chunks) is None
    assert _answer_ukt_query("biaya kuliah s2 sains data uinsa", ukt_chunks) is None

    # 15. Daftar jalur seleksi PMB (termasuk typo 'jalur pendaftara PMB Uinsa' & 'jalur PMB uinsa')
    pmb_jalur_chunk = {
        "text": (
            "1. Jalur Seleksi Masuk S1 dan Pascasarjana (PMB 2026/2027)\n"
            "(Unit: Universitas; Topik: PMB)\n"
            "Seluruh informasi resmi pendaftaran mahasiswa baru UINSA dipusatkan pada portal https://pmb.uinsa.ac.id.\n"
            "- Jalur Seleksi Nasional S1:\n"
            "(1) SNBP (Seleksi Nasional Berdasarkan Prestasi): berbasis nilai rapor.\n"
            "(2) SNBT (Seleksi Nasional Berdasarkan Tes): berbasis skor UTBK.\n"
            "(3) SPAN-PTKIN: berbasis nilai rapor PTKIN.\n"
            "(4) UM-PTKIN: ujian SSE/CBT PTKIN.\n"
            "- Jalur Seleksi Mandiri UINSA 2026/2027:\n"
            "(1) Mandiri Prestasi S1 berbayar: seleksi berkas tiga kategori.\n"
            "(2) Mandiri Reguler S1 berbayar: CBT lokal UINSA."
        )
    }
    for q_pmb in ("jalur pendaftara PMB Uinsa", "jalur PMB uinsa", "apa saja jalur masuk uinsa"):
        ans_p = _format_complete_structured_list(q_pmb, [pmb_jalur_chunk])
        assert ans_p is not None and "SNBP" in ans_p and "UM-PTKIN" in ans_p and "Mandiri Prestasi" in ans_p, f"{q_pmb} -> {ans_p}"
    assert _format_complete_structured_list("syarat daftar ulang PMB uinsa", [pmb_jalur_chunk]) is None

    # 16. Ekstraksi arsip ZIP model cloud (zip bersarang & proteksi Zip-Slip)
    import tempfile
    import zipfile
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        nested_zip = td_path / "nested.zip"
        with zipfile.ZipFile(nested_zip, "w") as zf:
            zf.writestr("uinsagpt_model_v14/config.json", '{"model_type":"t5"}')
            zf.writestr("uinsagpt_model_v14/model.safetensors", b"dummy")
            zf.writestr("uinsagpt_model_v14/ignored.exe", b"nope")
        out_dir = _extract_model_zip(nested_zip, td_path / "out")
        assert (out_dir / "config.json").is_file() and (out_dir / "model.safetensors").is_file()
        assert not (out_dir / "ignored.exe").exists()

        evil_zip = td_path / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../escape.json", "{}")
        try:
            _extract_model_zip(evil_zip, td_path / "out_evil")
            raise AssertionError("Zip-Slip seharusnya ditolak!")
        except ValueError:
            pass

    # 17. 5 kueri profil inti (kepanjangan/typo kapampangan, tokoh Sunan Ampel, daftar fakultas, Twin Towers, kelebihan UINSA)
    import json
    real_chunks = json.loads((PROJECT_ROOT / "vectorstore" / "chunks.json").read_text(encoding="utf-8"))
    ans1, _ = _answer_uinsa_profile_query("apa Kapampangan dari uinsa", real_chunks)
    assert "Universitas Islam Negeri Sunan Ampel" in ans1, ans1
    ans3, _ = _answer_uinsa_profile_query("siapa nama tokoh yang menjadi inspirasi nama uinsa", real_chunks)
    assert "Sunan Ampel" in ans3 and "Wali Songo" in ans3, ans3
    ans4, _ = _answer_uinsa_profile_query("apa saja fakultas yang ada di uinsa", real_chunks)
    assert "10 Fakultas" in ans4 and "Fakultas Sains dan Teknologi" in ans4 and "Fakultas Kedokteran" in ans4 and "Pascasarjana" in ans4, ans4
    ans6, _ = _answer_uinsa_profile_query("konsep integrasi twin towers adalah", real_chunks)
    assert "Integrated Twin-Towers" in ans6 and "Islamisasi nalar" in ans6, ans6
    ans10, _ = _answer_uinsa_profile_query("kelebihan uinsa dibanding universitas lain", real_chunks)
    assert "Unggul" in ans10 and "Twin-Towers" in ans10 and "IPI / SPI" in ans10, ans10
    # Guard: kueri dekanat/prodi/fakultas tertentu tidak boleh dibajak handler daftar seluruh fakultas
    assert _answer_uinsa_profile_query("siapa dekan fakultas sains dan teknologi", real_chunks) is None
    assert _answer_uinsa_profile_query("apa saja prodi fakultas sains dan teknologi", real_chunks) is None




if __name__ == "__main__":
    run_all_tests()
    print("ALL RAG GUARD REGRESSION TESTS PASSED!")
