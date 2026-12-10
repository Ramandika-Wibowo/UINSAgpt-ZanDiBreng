"""Skrip evaluasi model UinsaGPT pada test.jsonl (Exact Match, Token F1, ROUGE-L)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

from src.rag_engine import (
    DEFAULT_MODEL_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_VECTORSTORE_DIR,
    UinsaGPTEngine,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_FILE = PROJECT_ROOT / "data" / "dataset" / "Dataset_Uinsa12.csv"


def normalize_answer(text: str) -> str:
    """Normalisasi teks standar QA (lowercase, hapus tanda baca & spasi berlebih)."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Menghitung Exact Match (1.0 jika sama persis setelah normalisasi, else 0.0)."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Menghitung Token-level F1-Score berbasis overlap kata."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def _lcs_length(seq_a: list[str], seq_b: list[str]) -> int:
    """Menghitung panjang Longest Common Subsequence secara dinamis."""
    if not seq_a or not seq_b:
        return 0
    dp = [0] * (len(seq_b) + 1)
    for tok_a in seq_a:
        prev = 0
        for j, tok_b in enumerate(seq_b, start=1):
            temp = dp[j]
            if tok_a == tok_b:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


def compute_rouge_l(prediction: str, ground_truth: str) -> float:
    """Menghitung ROUGE-L F1-Score berbasis Longest Common Subsequence."""
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        return float(scorer.score(ground_truth, prediction)["rougeL"].fmeasure)
    except ImportError:
        pred_tokens = normalize_answer(prediction).split()
        gold_tokens = normalize_answer(ground_truth).split()
        if not pred_tokens and not gold_tokens:
            return 1.0
        if not pred_tokens or not gold_tokens:
            return 0.0
        lcs = _lcs_length(pred_tokens, gold_tokens)
        if lcs == 0:
            return 0.0
        prec = lcs / len(pred_tokens)
        rec = lcs / len(gold_tokens)
        return (2.0 * prec * rec) / (prec + rec)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Memuat baris uji dari file JSONL atau CSV (partisi Testing untuk format Dataset_Uinsa*.csv)."""
    if not path.is_file():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {path}")

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if any("partition" in r for r in rows):
            rows = [r for r in rows if r.get("partition") == "Testing"]
        return [
            {
                "id": r.get("id", f"csv_{i}"),
                "question": r["question"],
                "answer": r.get("answer") or r.get("target_text", ""),
                "context": r.get("context", ""),
                "is_negative": str(r.get("is_negative", "False")).lower() == "true",
            }
            for i, r in enumerate(rows, start=1)
        ]

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Baris {line_num} pada {path} bukan JSON valid: {exc}"
                ) from exc
    return records


def _strip_mock_note(prediction: str) -> str:
    """Menghapus catatan footer Mock Mode agar metrik mengevaluasi teks jawaban inti."""
    marker = "\n\n_(Catatan: Jawaban simulasi"
    if marker in prediction:
        return prediction.split(marker, maxsplit=1)[0].strip()
    return prediction.strip()


def evaluate_dataset(
    test_file: Path = DEFAULT_TEST_FILE,
    model_dir: Path = DEFAULT_MODEL_DIR,
    vectorstore_dir: Path = DEFAULT_VECTORSTORE_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    use_rag: bool = False,
    top_k: int = 3,
    force_mock: bool = False,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Mengevaluasi performa model terhadap test.jsonl."""
    records = load_jsonl(test_file)
    if max_samples is not None:
        records = records[:max_samples]

    if not records:
        raise ValueError(f"Dataset uji kosong: {test_file}")

    engine = UinsaGPTEngine(
        model_dir=model_dir,
        vectorstore_dir=vectorstore_dir,
        raw_dir=raw_dir,
        force_mock=force_mock,
    )

    details: list[dict[str, Any]] = []
    em_scores: list[float] = []
    f1_scores: list[float] = []
    rouge_scores: list[float] = []

    for idx, row in enumerate(records, start=1):
        question = row["question"]
        gold_answer = row["answer"]
        gold_context = row.get("context", "")

        if use_rag:
            result = engine.ask(question=question, top_k=top_k)
            raw_pred = result["answer"]
        else:
            raw_pred = engine.generate_from_context(
                question=question,
                context_text=gold_context,
            )

        prediction = _strip_mock_note(raw_pred)
        em = compute_exact_match(prediction, gold_answer)
        f1 = compute_token_f1(prediction, gold_answer)
        rouge_l = compute_rouge_l(prediction, gold_answer)

        em_scores.append(em)
        f1_scores.append(f1)
        rouge_scores.append(rouge_l)

        details.append(
            {
                "id": row.get("id", f"sample_{idx}"),
                "question": question,
                "ground_truth": gold_answer,
                "prediction": prediction,
                "is_negative": bool(row.get("is_negative", False)),
                "exact_match": round(em, 4),
                "token_f1": round(f1, 4),
                "rouge_l": round(rouge_l, 4),
            }
        )

    n = len(details)
    summary = {
        "mode": "mock" if engine.is_mock_mode else "active_finetuned",
        "evaluation_type": "end_to_end_rag" if use_rag else "oracle_context_qa",
        "num_samples": n,
        "exact_match": round(sum(em_scores) / n, 4),
        "token_f1": round(sum(f1_scores) / n, 4),
        "rouge_l": round(sum(rouge_scores) / n, 4),
        "details": details,
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluasi UinsaGPT pada test.jsonl (EM, Token F1, ROUGE-L)."
    )
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--vectorstore-dir", type=Path, default=DEFAULT_VECTORSTORE_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--use-rag",
        action="store_true",
        help="Evaluasi end-to-end dengan retrieval RAG (default: konteks gold test.jsonl).",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Paksa berjalan dalam Mock Mode untuk pengujian pipeline evaluasi.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Opsional: simpan laporan evaluasi ke file JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate_dataset(
        test_file=args.test_file,
        model_dir=args.model_dir,
        vectorstore_dir=args.vectorstore_dir,
        raw_dir=args.raw_dir,
        use_rag=args.use_rag,
        top_k=args.top_k,
        force_mock=args.mock,
        max_samples=args.max_samples,
    )

    print("=" * 64)
    print("HASIL EVALUASI UINSAGPT")
    print("=" * 64)
    print(f"Mode Engine     : {report['mode']}")
    print(f"Tipe Evaluasi   : {report['evaluation_type']}")
    print(f"Jumlah Sampel   : {report['num_samples']}")
    print(f"Exact Match (EM): {report['exact_match'] * 100:.2f}%")
    print(f"Token F1-Score  : {report['token_f1'] * 100:.2f}%")
    print(f"ROUGE-L F1      : {report['rouge_l'] * 100:.2f}%")
    print("-" * 64)

    for item in report["details"]:
        print(f"[{item['id']}] Q: {item['question']}")
        print(f"  Gold : {item['ground_truth']}")
        print(f"  Pred : {item['prediction']}")
        print(
            f"  EM={item['exact_match']:.2f} | "
            f"F1={item['token_f1']:.2f} | ROUGE-L={item['rouge_l']:.2f}"
        )

    if args.output_file is not None:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        with args.output_file.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nLaporan disimpan ke: {args.output_file}")


if __name__ == "__main__":
    main()
