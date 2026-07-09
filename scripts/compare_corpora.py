"""So sánh kết quả eval RAGAS giữa nhiều corpus (cross-corpus comparison).

Đọc các report JSON đã có (không gọi API), tổng hợp điểm theo (corpus × mode),
xuất bảng markdown cho thấy xếp hạng mode THAY ĐỔI thế nào giữa các bộ dữ liệu
— minh chứng cho luận điểm "không có phương pháp tốt nhất, chỉ có phù hợp nhất".

Cách dùng:
    python scripts/compare_corpora.py
    python scripts/compare_corpora.py --reports "VN law=storage/reports/ragas_evaluation_report.json" "HotpotQA=storage_hotpotqa/reports/ragas_hotpotqa_v2.json"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.common.utils import load_json

# Metric dùng cho so sánh. generation health = mean(correctness, completeness)
# (nhất quán với use-case map trong evaluate_ragas.py).
GEN_METRICS = ["answer_correctness", "completeness", "faithfulness", "answer_relevance"]
RET_METRICS = ["context_recall", "chunk_utilization"]

DEFAULT_REPORTS = [
    ("VN law (12q)", "storage/reports/ragas_evaluation_report.json"),
    ("UltraDomain (20q)", "storage/reports/ragas_ultradomain_20q.json"),
    ("HotpotQA (25q)", "storage_hotpotqa/reports/ragas_hotpotqa.json"),
]


def _mean(values: list[float | None]) -> float | None:
    """Mean bỏ None — nhất quán với _metric_mean trong evaluate_ragas."""
    ok = [float(v) for v in values if v is not None]
    return round(sum(ok) / len(ok), 4) if ok else None


def _fmt(v: float | None) -> str:
    return f"{v:.3f}" if v is not None else "N/A"


def load_report(path: Path) -> dict[str, dict[str, float | None]]:
    """Trả {mode: {metric: mean}} tính lại từ detailed_results (bỏ None).

    Tính từ detailed thay vì tin overall_scores để cách xử lý None đồng nhất
    giữa các file report sinh ở các phiên bản code khác nhau.
    """
    data = load_json(path, default=None)
    if not isinstance(data, dict):
        return {}
    detailed = data.get("detailed_results", []) or []
    by_mode: dict[str, list[dict]] = {}
    for row in detailed:
        by_mode.setdefault(str(row.get("mode") or ""), []).append(row)

    out: dict[str, dict[str, float | None]] = {}
    for mode, rows in by_mode.items():
        if not mode:
            continue
        metrics: dict[str, float | None] = {}
        for m in GEN_METRICS + RET_METRICS:
            metrics[m] = _mean([r.get(m) for r in rows])
        # Coverage: bao nhiêu % câu có điểm correctness (đo độ tin của bảng)
        n_scored = sum(1 for r in rows if r.get("answer_correctness") is not None)
        metrics["_coverage"] = round(n_scored / max(1, len(rows)), 3)
        metrics["_gen_health"] = _mean([metrics.get("answer_correctness"), metrics.get("completeness")])
        out[mode] = metrics
    return out


def build_markdown(corpora: list[tuple[str, dict[str, dict[str, float | None]]]]) -> str:
    all_modes = sorted({m for _, scores in corpora for m in scores})
    lines: list[str] = []
    lines.append("# So Sánh Cross-Corpus: Xếp Hạng RAG Thay Đổi Theo Bộ Dữ Liệu\n")
    lines.append("Điểm tính lại từ `detailed_results` của từng report (mean bỏ N/A). ")
    lines.append("**Generation Health = mean(Answer Correctness, Completeness)** — trục xếp hạng chính.\n")

    # Bảng 1: Generation Health theo corpus × mode (bảng chính)
    lines.append("\n## 1. Generation Health theo corpus (trục chính)\n")
    header = "| Mode | " + " | ".join(label for label, _ in corpora) + " |"
    sep = "| :--- |" + " :---: |" * len(corpora)
    lines.append(header)
    lines.append(sep)
    for mode in all_modes:
        cells = []
        for _, scores in corpora:
            cells.append(_fmt(scores.get(mode, {}).get("_gen_health")))
        lines.append(f"| `{mode}` | " + " | ".join(cells) + " |")

    # Bảng 2: Xếp hạng top-5 mỗi corpus
    lines.append("\n## 2. Top-5 mỗi corpus (theo Generation Health)\n")
    lines.append("| Hạng | " + " | ".join(label for label, _ in corpora) + " |")
    lines.append("| :---: |" + " :--- |" * len(corpora))
    rankings = []
    for _, scores in corpora:
        ranked = sorted(
            ((m, s.get("_gen_health")) for m, s in scores.items() if s.get("_gen_health") is not None),
            key=lambda x: x[1], reverse=True,
        )
        rankings.append(ranked)
    for i in range(5):
        row = [f"| {i+1} "]
        for ranked in rankings:
            if i < len(ranked):
                row.append(f"| `{ranked[i][0]}` ({ranked[i][1]:.3f}) ")
            else:
                row.append("| — ")
        lines.append("".join(row) + "|")

    # Bảng 3: chi tiết từng metric mỗi corpus
    for label, scores in corpora:
        lines.append(f"\n## 3. Chi tiết: {label}\n")
        lines.append("| Mode | Correct | Complete | Faithful | AnswerRel | Recall | ChunkUtil | Coverage |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mode in sorted(scores):
            s = scores[mode]
            cov = s.get("_coverage")
            cov_s = f"{cov*100:.0f}%" if cov is not None else "?"
            lines.append(
                f"| `{mode}` | {_fmt(s.get('answer_correctness'))} | {_fmt(s.get('completeness'))} | "
                f"{_fmt(s.get('faithfulness'))} | {_fmt(s.get('answer_relevance'))} | "
                f"{_fmt(s.get('context_recall'))} | {_fmt(s.get('chunk_utilization'))} | {cov_s} |"
            )

    # Phân tích tự sinh: mode đổi hạng mạnh nhất
    lines.append("\n## 4. Biến động xếp hạng giữa các corpus (tự sinh)\n")
    rank_by_corpus: list[dict[str, int]] = []
    for ranked in rankings:
        rank_by_corpus.append({m: i + 1 for i, (m, _) in enumerate(ranked)})
    common = set(all_modes)
    for rmap in rank_by_corpus:
        common &= set(rmap)
    swings = []
    for mode in common:
        ranks = [rmap[mode] for rmap in rank_by_corpus]
        swings.append((max(ranks) - min(ranks), mode, ranks))
    swings.sort(reverse=True)
    lines.append("| Mode | Hạng theo corpus (" + " → ".join(label for label, _ in corpora) + ") | Biên độ |")
    lines.append("| :--- | :---: | :---: |")
    for swing, mode, ranks in swings:
        lines.append(f"| `{mode}` | " + " → ".join(str(r) for r in ranks) + f" | {swing} |")
    if swings and swings[0][0] >= 3:
        top_swing = swings[0]
        lines.append(
            f"\n> Biến động lớn nhất: `{top_swing[1]}` đổi {top_swing[0]} hạng giữa các corpus — "
            "bằng chứng trực tiếp cho luận điểm *không có phương pháp tốt nhất tuyệt đối, "
            "chỉ có phương pháp phù hợp nhất với đặc thù dữ liệu*.\n"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="So sánh eval RAGAS giữa nhiều corpus.")
    parser.add_argument(
        "--reports", nargs="*", default=None,
        help='Danh sách "label=path/to/report.json". Mặc định: VN law + UltraDomain + HotpotQA.',
    )
    parser.add_argument("--output-md", dest="output_md", default="storage/reports/cross_corpus_comparison.md")
    args = parser.parse_args()

    pairs: list[tuple[str, str]] = []
    if args.reports:
        for spec in args.reports:
            label, _, path = spec.partition("=")
            if not path:
                raise SystemExit(f"Sai định dạng --reports: '{spec}' (cần label=path)")
            pairs.append((label, path))
    else:
        pairs = list(DEFAULT_REPORTS)

    corpora: list[tuple[str, dict]] = []
    for label, rel in pairs:
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            print(f"[Bỏ qua] {label}: không tìm thấy {path}")
            continue
        scores = load_report(path)
        if scores:
            corpora.append((label, scores))
            print(f"[OK] {label}: {len(scores)} modes từ {path.name}")
        else:
            print(f"[Bỏ qua] {label}: report rỗng/không đúng schema")

    if len(corpora) < 2:
        raise SystemExit("Cần ít nhất 2 corpus có report hợp lệ để so sánh.")

    md = build_markdown(corpora)
    out_path = Path(args.output_md)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"\nĐã ghi báo cáo so sánh: {out_path}")


if __name__ == "__main__":
    main()
