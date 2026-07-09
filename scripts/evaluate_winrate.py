from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    import requests
    from functools import partial
    requests.Session.request = partial(requests.Session.request, verify=False)
except ImportError:
    pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.env import load_project_env
from src.common.llm_service import openai_client, generate_vilao_answer
from src.common.storage_paths import reports_dir
from src.common.utils import ensure_dir, load_json, save_json
from scripts.evaluate_ragas import run_retrieval_mode

# evaluate_ragas set HF_HUB_OFFLINE=1 ở top-level (chạy lúc import trên) → ép offline,
# khiến cross-encoder không tải được model lần đầu. Gỡ để reranker tải/đọc cache bình thường.
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
os.environ.pop("HF_HUB_DISABLE_SSL_VERIFY", None)

# Tiêu chí win-rate theo paper GraphRAG (sensemaking toàn cục).
CRITERIA = {
    "comprehensiveness": "Câu trả lời bao quát được bao nhiêu khía cạnh và chi tiết của câu hỏi?",
    "diversity": "Câu trả lời đa dạng, phong phú, cung cấp nhiều góc nhìn khác nhau đến mức nào?",
    "empowerment": "Câu trả lời giúp người đọc hiểu vấn đề và tự đưa ra phán đoán sáng suốt đến mức nào?",
    "directness": "Câu trả lời trả lời trực tiếp, cụ thể, rõ ràng vào câu hỏi đến mức nào?",
}

MODE_LABELS = {
    "lightrag_opt": "LightRAG Optimized",
    "lightrag_paper": "LightRAG Paper",
    "graphrag_opt": "GraphRAG Optimized",
    "graphrag_paper": "GraphRAG Paper",
    "raptor": "RAPTOR Collapsed",
    "raptor_traversal": "RAPTOR Traversal",
    "naive_dense": "Naive Dense",
    "dense_rerank": "Dense + Rerank",
    "dense_qopt": "Dense + QueryOpt",
    "dense_rerank_qopt": "Dense + Rerank + QueryOpt",
    "naive": "Naive TF-IDF",
}

JUDGE_PROMPT = """Bạn là giám khảo đánh giá hệ thống RAG cho câu hỏi tổng hợp (sensemaking).
So sánh HAI câu trả lời cho cùng một câu hỏi và chọn câu nào tốt hơn theo từng tiêu chí.

[Câu hỏi]: {question}

[Câu trả lời A]:
{answer_a}

[Câu trả lời B]:
{answer_b}

Với MỖI tiêu chí dưới đây, chọn "A", "B", hoặc "tie" (ngang nhau):
- comprehensiveness: {comprehensiveness}
- diversity: {diversity}
- empowerment: {empowerment}
- directness: {directness}

Trả về DUY NHẤT chuỗi JSON thô (không markdown):
{{"comprehensiveness": "A/B/tie", "diversity": "A/B/tie", "empowerment": "A/B/tie", "directness": "A/B/tie", "overall": "A/B/tie", "reason": "lý do ngắn gọn bằng tiếng Việt"}}
"""


def _gen_for_mode(mode: str, question: str, storage_dir: Path) -> str:
    retrieved = run_retrieval_mode(mode, question, storage_dir)
    answered = generate_vilao_answer(question, retrieved, language="Vietnamese")
    return str(answered.get("answer") or "").strip()


def _judge_pair(client, model: str, question: str, ans_a: str, ans_b: str) -> dict[str, str]:
    prompt = JUDGE_PROMPT.format(
        question=question, answer_a=ans_a or "(rỗng)", answer_b=ans_b or "(rỗng)", **CRITERIA
    )
    try:
        resp = client.responses.create(
            model=model,
            instructions="Bạn là giám khảo công bằng, chỉ trả về JSON.",
            input=prompt,
            max_output_tokens=500,
            temperature=0.0,
        )
        txt = (getattr(resp, "output_text", "") or "").strip()
        if txt.startswith("```"):
            txt = txt.split("```")[1].lstrip("json").strip() if "```" in txt else txt
        return json.loads(txt)
    except Exception as exc:
        return {"overall": "tie", "comprehensiveness": "tie", "diversity": "tie",
                "empowerment": "tie", "directness": "tie", "reason": f"judge_error: {exc}"}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Pairwise win-rate eval cho câu hỏi sensemaking.")
    parser.add_argument("--dataset", default="config/eval_sensemaking.json")
    parser.add_argument("--judge-model", dest="judge_model", default="ah/sonnet-4-6")
    parser.add_argument("--modes", default="naive_dense,dense_rerank,dense_qopt,dense_rerank_qopt,graphrag_opt,graphrag_paper,lightrag_opt,lightrag_paper,raptor,raptor_traversal")
    parser.add_argument("--output-json", dest="output_json", default="winrate_report.json")
    parser.add_argument("--output-md", dest="output_md", default="winrate_report.md")
    args = parser.parse_args()

    load_project_env()
    client = openai_client()
    if client is None:
        print("Error: Vilao client không khởi tạo được.")
        sys.exit(1)

    storage_dir = ROOT / "storage"
    ds_path = Path(args.dataset)
    if not ds_path.is_absolute():
        ds_path = ROOT / ds_path
    dataset = load_json(ds_path, default=[]) or []
    if not dataset:
        print(f"Error: dataset rỗng tại {ds_path}")
        sys.exit(1)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    print(f"Win-rate trên {len(dataset)} câu sensemaking, {len(modes)} mode, judge={args.judge_model}")

    # Phase 1: sinh câu trả lời mỗi (mode, câu).
    answers: dict[str, list[str]] = {m: [] for m in modes}
    for q_idx, item in enumerate(dataset, start=1):
        question = item["question"]
        for mode in modes:
            print(f"  [q{q_idx}] gen {MODE_LABELS.get(mode, mode)}...", flush=True)
            answers[mode].append(_gen_for_mode(mode, question, storage_dir))

    # Phase 2: pairwise, 2 chiều (A,B) và (B,A) để chống bias vị trí.
    crit_keys = list(CRITERIA.keys()) + ["overall"]
    wins = {m: {c: 0.0 for c in crit_keys} for m in modes}
    losses = {m: {c: 0.0 for c in crit_keys} for m in modes}
    ties = {m: {c: 0.0 for c in crit_keys} for m in modes}
    details: list[dict[str, Any]] = []

    def _tally(mode_a, mode_b, verdict, swap):
        # swap=False: A=mode_a, B=mode_b. swap=True: A=mode_b, B=mode_a.
        for c in crit_keys:
            v = str(verdict.get(c, "tie")).strip().upper()
            real = v
            if swap:
                if v == "A": real = "B"
                elif v == "B": real = "A"
            if real == "A":
                wins[mode_a][c] += 1; losses[mode_b][c] += 1
            elif real == "B":
                wins[mode_b][c] += 1; losses[mode_a][c] += 1
            else:
                ties[mode_a][c] += 1; ties[mode_b][c] += 1

    for q_idx, item in enumerate(dataset):
        question = item["question"]
        for i in range(len(modes)):
            for j in range(i + 1, len(modes)):
                ma, mb = modes[i], modes[j]
                aa, ab = answers[ma][q_idx], answers[mb][q_idx]
                v1 = _judge_pair(client, args.judge_model, question, aa, ab)
                _tally(ma, mb, v1, swap=False)
                v2 = _judge_pair(client, args.judge_model, question, ab, aa)
                _tally(ma, mb, v2, swap=True)
                details.append({"q": question[:60], "a": ma, "b": mb,
                                "v_ab": v1.get("overall"), "v_ba": v2.get("overall")})
        print(f"  [q{q_idx+1}] judged {len(modes)*(len(modes)-1)//2} cặp x2 chiều", flush=True)

    # Win-rate tổng (chỉ tiêu chí overall): win / (tổng trận đã chấm).
    summary = {}
    for m in modes:
        row = {}
        for c in crit_keys:
            w, l, t = wins[m][c], losses[m][c], ties[m][c]
            total = w + l + t
            row[c] = round((w + 0.5 * t) / total, 4) if total else 0.0
        summary[m] = row

    out_dir = reports_dir(storage_dir)
    ensure_dir(out_dir)
    jp = Path(args.output_json)
    jp = jp if jp.is_absolute() else out_dir / jp.name
    mp = Path(args.output_md)
    mp = mp if mp.is_absolute() else out_dir / mp.name

    save_json(jp, {"judge_model": args.judge_model, "modes": MODE_LABELS,
                   "win_rate": summary, "wins": wins, "losses": losses, "ties": ties,
                   "n_questions": len(dataset), "details": details})

    ranked = sorted(modes, key=lambda m: summary[m]["overall"], reverse=True)
    md = ["# Báo Cáo Win-Rate (Pairwise) - Câu Hỏi Sensemaking\n",
          f"**Giám khảo:** `{args.judge_model}` | **Số câu:** {len(dataset)} | **Chấm 2 chiều chống bias vị trí**\n",
          "Win-rate = (số trận thắng + 0.5 × số trận hòa) / tổng số trận. Thang [0,1], cao hơn = tốt hơn.\n",
          "## Bảng xếp hạng (theo overall)\n",
          "| Hạng | Mode | Overall | Comprehensiveness | Diversity | Empowerment | Directness |\n",
          "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n"]
    for rank, m in enumerate(ranked, start=1):
        s = summary[m]
        md.append(f"| {rank} | **{MODE_LABELS.get(m, m)}** | **{s['overall']:.3f}** | "
                  f"{s['comprehensiveness']:.3f} | {s['diversity']:.3f} | {s['empowerment']:.3f} | {s['directness']:.3f} |\n")
    md.append("\n*Win-rate 0.5 = ngang trung bình. >0.5 thắng nhiều hơn thua.*\n")

    with open(mp, "w", encoding="utf-8") as f:
        f.writelines(md)

    print("\nHoàn tất win-rate eval!")
    print(f"- JSON: {jp}")
    print(f"- MD: {mp}")
    print("\nXếp hạng overall:")
    for rank, m in enumerate(ranked, start=1):
        print(f"  {rank}. {MODE_LABELS.get(m, m)}: {summary[m]['overall']:.3f}")


if __name__ == "__main__":
    main()
