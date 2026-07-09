"""Tạo subset HotpotQA (distractor setting) cho thí nghiệm cross-domain nhiễu cao.

HotpotQA distractor: mỗi câu kèm sẵn 2 đoạn gold + 8 đoạn distractor (mini Wikipedia).
Chiến lược:
- Stream validation split (không tải full ~hàng trăm MB).
- N_EVAL câu đầu (full-match được đảm bảo) làm eval set; gom mọi đoạn context của chúng.
- Tiếp tục gom đoạn (dedup theo title) tới ~TARGET_PARAGRAPHS để tạo biển nhiễu.
- Mỗi đoạn = 1 file .md (1 mini-article) trong processed_hotpotqa/.
- Eval dataset -> config/eval_hotpotqa_subset.json.
- KHÔNG embed/build ở đây — build pipeline sẽ chunk + embed qwen3 + dựng downstream.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "processed_hotpotqa"
N_EVAL = 25
TARGET_PARAGRAPHS = 1200


def _safe(title: str, idx: int) -> str:
    s = re.sub(r"[^\w\s-]", "", title)[:50].strip().replace(" ", "_")
    return s or f"para{idx:04d}"


def _context_pairs(ctx):
    """Chuẩn hóa context HotpotQA về list[(title, paragraph_text)] dù là dict-of-lists hay list-of-pairs."""
    pairs = []
    if isinstance(ctx, dict) and "title" in ctx and "sentences" in ctx:
        for t, sents in zip(ctx["title"], ctx["sentences"]):
            pairs.append((str(t), " ".join(s.strip() for s in sents).strip()))
    elif isinstance(ctx, list):
        for item in ctx:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                t, sents = item
                txt = " ".join(s.strip() for s in sents).strip() if isinstance(sents, list) else str(sents)
                pairs.append((str(t), txt))
    return pairs


def main():
    from datasets import load_dataset
    print("Đang stream HotpotQA distractor (validation)...", flush=True)
    ds = None
    last_err = None
    for repo in ["hotpotqa/hotpot_qa", "hotpot_qa"]:
        try:
            ds = load_dataset(repo, "distractor", split="validation", streaming=True)
            print(f"  Loaded từ repo '{repo}'", flush=True)
            break
        except Exception as e:
            last_err = e
            print(f"  Thử '{repo}' thất bại: {str(e)[:100]}", flush=True)
    if ds is None:
        print(f"[Lỗi load_dataset] {last_err}", flush=True)
        sys.exit(1)

    PROC.mkdir(parents=True, exist_ok=True)
    pool: dict[str, str] = {}          # title -> paragraph text (dedup theo title)
    eval_set = []

    for i, row in enumerate(ds):
        pairs = _context_pairs(row.get("context"))
        if not pairs:
            continue
        # N_EVAL câu đầu: làm eval + đảm bảo gold của chúng vào pool
        if len(eval_set) < N_EVAL:
            sup_titles = list((row.get("supporting_facts") or {}).get("title") or [])
            ctx_titles = {t for t, _ in pairs}
            if all(t in ctx_titles for t in sup_titles) and sup_titles:
                qtype = "comparison" if str(row.get("type")) == "comparison" else "multihop"
                eval_set.append({
                    "type": qtype,
                    "question": str(row.get("question") or "").strip(),
                    "ground_truth": str(row.get("answer") or "").strip(),
                })
        # Gom đoạn vào pool
        for t, txt in pairs:
            if t not in pool and txt:
                pool[t] = txt
        if len(pool) >= TARGET_PARAGRAPHS and len(eval_set) >= N_EVAL:
            break

    print(f"Eval: {len(eval_set)} câu | Pool: {len(pool)} đoạn (mini-article)", flush=True)

    # Ghi mỗi đoạn 1 file .md
    written = 0
    for idx, (title, txt) in enumerate(pool.items(), start=1):
        fname = f"hpqa{idx:04d}_{_safe(title, idx)}.md"
        (PROC / fname).write_text(f"# {title}\n\n{txt}\n", encoding="utf-8")
        written += 1

    (ROOT / "config" / "eval_hotpotqa_subset.json").write_text(
        json.dumps(eval_set, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from collections import Counter
    print(f"Đã ghi {written} file .md vào {PROC}", flush=True)
    print(f"Eval types: {dict(Counter(e['type'] for e in eval_set))}", flush=True)
    print(f"Eval dataset: config/eval_hotpotqa_subset.json", flush=True)
    print(f"Tín hiệu gold: ~{2*len(eval_set)}/{written} đoạn (~{100*2*len(eval_set)/max(written,1):.0f}%)", flush=True)


if __name__ == "__main__":
    main()
