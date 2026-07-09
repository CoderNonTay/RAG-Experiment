"""
convert_2wiki_to_md.py — Chuyển đổi 2WikiMultiHopQA JSON → Markdown.

Đọc file JSON từ raw/, trích xuất các bài viết Wikipedia duy nhất,
chuyển đổi sang Markdown và lưu vào processed/.

Đồng thời tạo eval_dataset.json mới từ các câu hỏi multi-hop.

Sử dụng:
    python scripts/convert_2wiki_to_md.py
    python scripts/convert_2wiki_to_md.py --target-mb 25
    python scripts/convert_2wiki_to_md.py --input raw/2wiki_validation.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Configuration ─────────────────────────────────────────────────
TARGET_SIZE_MB = 27
BATCH_SIZE_KB = 400
NUM_EVAL_QUESTIONS = 20
RANDOM_SEED = 42


def log(msg: str) -> None:
    print(f"[2Wiki→MD] {msg}", flush=True)


# ══════════════════════════════════════════════════════════════════
# Đọc JSON
# ══════════════════════════════════════════════════════════════════
def load_json_data(json_path: Path) -> list[dict]:
    """Đọc JSON lines (mỗi dòng 1 entry) hoặc JSON array."""
    log(f"Đang đọc: {json_path.name} ({json_path.stat().st_size / 1e6:.1f} MB)...")

    with open(json_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == "[":
            # JSON array
            data = json.load(f)
        else:
            # JSON lines
            data = [json.loads(line) for line in f if line.strip()]

    log(f"  Đọc được {len(data):,} entries.")
    return data


# ══════════════════════════════════════════════════════════════════
# Trích xuất bài viết Wikipedia
# ══════════════════════════════════════════════════════════════════
def extract_articles(data: list[dict]) -> tuple[dict[str, list[str]], Counter]:
    """
    Trích xuất các bài viết Wikipedia duy nhất từ context.
    Hỗ trợ 2 format:
      - Dict of lists: {"title": [...], "sentences": [[...], ...]}
      - List of tuples: [[title, [sent1, sent2, ...]], ...]
    """
    articles: dict[str, list[str]] = defaultdict(list)
    frequency: Counter = Counter()

    for entry in data:
        ctx = entry.get("context", {})
        titles_in_entry: set[str] = set()

        if isinstance(ctx, dict):
            # Format: {"title": [t1, t2, ...], "sentences": [[s1, s2], [s3, s4], ...]}
            titles = ctx.get("title", [])
            sentences_list = ctx.get("sentences", [])
            for i, title in enumerate(titles):
                title = str(title).strip()
                if not title:
                    continue
                titles_in_entry.add(title)
                if i < len(sentences_list):
                    sents = sentences_list[i]
                    existing = set(s.strip() for s in articles[title])
                    for s in sents:
                        s = str(s).strip()
                        if s and s not in existing:
                            articles[title].append(s)
                            existing.add(s)

        elif isinstance(ctx, list):
            # Format: [[title, [sent1, sent2, ...]], ...]
            for item in ctx:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    title = str(item[0]).strip()
                    sents = item[1] if isinstance(item[1], list) else []
                    if not title:
                        continue
                    titles_in_entry.add(title)
                    existing = set(s.strip() for s in articles[title])
                    for s in sents:
                        s = str(s).strip()
                        if s and s not in existing:
                            articles[title].append(s)
                            existing.add(s)

        for t in titles_in_entry:
            frequency[t] += 1

    # Sắp xếp theo tần suất xuất hiện (bài phổ biến nhất trước)
    sorted_articles: dict[str, list[str]] = {}
    for title, _ in frequency.most_common():
        if title in articles and articles[title]:
            sorted_articles[title] = articles[title]

    total_chars = sum(sum(len(s) for s in sents) for sents in sorted_articles.values())
    log(f"  Trích xuất: {len(sorted_articles):,} bài viết duy nhất")
    log(f"  Tổng ký tự: {total_chars / 1e6:.1f} MB")
    log(f"  Top-5 phổ biến: {[t for t, _ in frequency.most_common(5)]}")

    return sorted_articles, frequency


# ══════════════════════════════════════════════════════════════════
# Tạo file Markdown
# ══════════════════════════════════════════════════════════════════
def write_markdown(
    articles: dict[str, list[str]],
    output_dir: Path,
    target_mb: float,
) -> set[str]:
    """Ghi bài viết Wikipedia dạng Markdown vào output_dir."""
    # Xóa file cũ trong output_dir
    if output_dir.exists():
        for f in output_dir.iterdir():
            if f.is_file():
                f.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    target_bytes = int(target_mb * 1024 * 1024)
    batch_bytes = BATCH_SIZE_KB * 1024

    total_bytes = 0
    total_articles = 0
    file_count = 0
    current_sections: list[str] = []
    current_bytes = 0
    titles_used: set[str] = set()

    for title, sentences in articles.items():
        if total_bytes >= target_bytes:
            break

        text = " ".join(sentences)
        section = f"## {title}\n\n{text}\n\n---\n\n"
        section_bytes = len(section.encode("utf-8"))

        current_sections.append(section)
        current_bytes += section_bytes
        total_bytes += section_bytes
        total_articles += 1
        titles_used.add(title)

        if current_bytes >= batch_bytes:
            file_count += 1
            _flush_batch(output_dir, file_count, current_sections)
            current_sections = []
            current_bytes = 0

    if current_sections:
        file_count += 1
        _flush_batch(output_dir, file_count, current_sections)

    log(f"  Tạo {file_count} file MD, {total_articles:,} bài viết, {total_bytes / 1e6:.1f} MB")
    return titles_used


def _flush_batch(output_dir: Path, batch_num: int, sections: list[str]) -> None:
    filename = f"wikipedia_2wiki_{batch_num:03d}.md"
    filepath = output_dir / filename
    header = (
        f"# Wikipedia Knowledge Base — Batch {batch_num}\n\n"
        "Source: 2WikiMultiHopQA — Wikipedia paragraphs for multi-hop QA.\n\n---\n\n"
    )
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(header + "".join(sections))


# ══════════════════════════════════════════════════════════════════
# Tạo eval_dataset.json
# ══════════════════════════════════════════════════════════════════
def generate_eval_dataset(
    data: list[dict],
    titles_used: set[str],
    output_path: Path,
    num_questions: int,
) -> None:
    """Tạo bộ câu hỏi đánh giá từ các câu hỏi multi-hop."""
    candidates: list[dict] = []

    for entry in data:
        sf = entry.get("supporting_facts", {})

        # Lấy supporting titles
        if isinstance(sf, dict):
            supporting_titles = set(str(t).strip() for t in sf.get("title", []))
        elif isinstance(sf, list):
            supporting_titles = set(str(item[0]).strip() for item in sf if isinstance(item, (list, tuple)))
        else:
            continue

        if not supporting_titles or not supporting_titles.issubset(titles_used):
            continue

        # Lấy supporting text
        ctx = entry.get("context", {})
        supporting_parts: list[str] = []
        if isinstance(ctx, dict):
            for i, title in enumerate(ctx.get("title", [])):
                if str(title).strip() in supporting_titles:
                    sents = ctx.get("sentences", [])[i] if i < len(ctx.get("sentences", [])) else []
                    supporting_parts.append(f"{title}: {' '.join(str(s) for s in sents)}")
        elif isinstance(ctx, list):
            for item in ctx:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    if str(item[0]).strip() in supporting_titles:
                        sents = item[1] if isinstance(item[1], list) else []
                        supporting_parts.append(f"{item[0]}: {' '.join(str(s) for s in sents)}")

        candidates.append({
            "question": entry.get("question", ""),
            "answer": entry.get("answer", ""),
            "type": entry.get("type", "bridge"),
            "supporting_titles": sorted(supporting_titles),
            "supporting_text": " | ".join(supporting_parts),
        })

    log(f"  Tìm thấy {len(candidates):,} câu hỏi hợp lệ cho corpus")

    # Chọn câu hỏi đa dạng
    selected = _select_diverse(candidates, num_questions)

    eval_data: list[dict] = []
    for q in selected:
        q_type = "global" if q["type"] == "comparison" else "local"
        supporting = q.get("supporting_text", "")
        if len(supporting) > 600:
            supporting = supporting[:600] + "..."
        ground_truth = f"{q['answer']}. Supporting evidence: {supporting}" if supporting else q["answer"]

        eval_data.append({
            "question": q["question"],
            "ground_truth": ground_truth,
            "type": q_type,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)

    bridge = sum(1 for q in selected if q["type"] != "comparison")
    comp = sum(1 for q in selected if q["type"] == "comparison")
    log(f"  Lưu {len(eval_data)} câu hỏi (bridge={bridge}, comparison={comp}) → {output_path.name}")

    for i, q in enumerate(eval_data[:3], 1):
        log(f"    {i}. [{q['type']}] {q['question']}")
        log(f"       → {q['ground_truth'][:100]}...")


def _select_diverse(candidates: list[dict], n: int) -> list[dict]:
    random.seed(RANDOM_SEED)
    comparisons = [q for q in candidates if q["type"] == "comparison"]
    bridges = [q for q in candidates if q["type"] != "comparison"]

    selected: list[dict] = []
    comp_count = min(8, len(comparisons))
    bridge_count = min(n - comp_count, len(bridges))

    if comparisons:
        selected.extend(random.sample(comparisons, comp_count))
    if bridges:
        selected.extend(random.sample(bridges, bridge_count))

    if len(selected) < n:
        used = {q["question"] for q in selected}
        remaining = [q for q in candidates if q["question"] not in used]
        random.shuffle(remaining)
        selected.extend(remaining[: n - len(selected)])

    return selected[:n]


# ══════════════════════════════════════════════════════════════════
# Xóa dữ liệu cũ
# ══════════════════════════════════════════════════════════════════
def clean_old_data() -> None:
    """Xóa dữ liệu cũ trong processed/, cleaned/, storage/."""
    log("Xóa dữ liệu cũ...")

    for dirname in ["processed", "cleaned"]:
        d = ROOT / dirname
        if d.exists():
            count = 0
            for item in d.iterdir():
                if item.is_file():
                    item.unlink()
                    count += 1
            if count:
                log(f"  ✓ Xóa {count} file trong {dirname}/")

    for subdir in ["stores", "traces", "reports"]:
        d = ROOT / "storage" / subdir
        if d.exists():
            count = 0
            for item in d.iterdir():
                if item.is_file():
                    item.unlink()
                    count += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    count += 1
            if count:
                log(f"  ✓ Xóa {count} file trong storage/{subdir}/")

    log("  Hoàn tất xóa dữ liệu cũ.")


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════
def main() -> None:
    parser = argparse.ArgumentParser(description="Chuyển đổi 2WikiMultiHopQA JSON → Markdown.")
    parser.add_argument("--input", default="raw/2wiki_validation.json", help="File JSON đầu vào")
    parser.add_argument("--target-mb", type=float, default=TARGET_SIZE_MB, help=f"Dung lượng mục tiêu (MB). Mặc định: {TARGET_SIZE_MB}")
    parser.add_argument("--num-eval", type=int, default=NUM_EVAL_QUESTIONS, help=f"Số câu hỏi eval. Mặc định: {NUM_EVAL_QUESTIONS}")
    parser.add_argument("--no-clean", action="store_true", help="Không xóa dữ liệu cũ")
    args = parser.parse_args()

    json_path = Path(args.input)
    if not json_path.is_absolute():
        json_path = ROOT / json_path

    if not json_path.exists():
        log(f"❌ Không tìm thấy file: {json_path}")
        sys.exit(1)

    log("=" * 60)
    log("  2WikiMultiHopQA → Markdown Conversion")
    log(f"  Target: ~{args.target_mb:.0f} MB | Eval: {args.num_eval} câu hỏi")
    log("=" * 60)

    # Bước 0: Xóa dữ liệu cũ
    if not args.no_clean:
        log("\n━━ Bước 0: Xóa dữ liệu cũ ━━━━━━━━━━━━━━━━━━━━━━")
        clean_old_data()

    # Bước 1: Đọc JSON
    log("\n━━ Bước 1: Đọc JSON ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    data = load_json_data(json_path)

    # Bước 2: Trích xuất bài viết Wikipedia
    log("\n━━ Bước 2: Trích xuất bài viết ━━━━━━━━━━━━━━━━━━━")
    articles, frequency = extract_articles(data)

    # Bước 3: Tạo Markdown → processed/
    log("\n━━ Bước 3: Tạo Markdown → processed/ ━━━━━━━━━━━━━")
    titles_used = write_markdown(articles, ROOT / "processed", args.target_mb)

    # Bước 4: Tạo eval dataset
    log("\n━━ Bước 4: Tạo eval_dataset.json ━━━━━━━━━━━━━━━━━")
    generate_eval_dataset(data, titles_used, ROOT / "config" / "eval_dataset.json", args.num_eval)

    log("\n" + "=" * 60)
    log("  ✅ HOÀN TẤT!")
    log("=" * 60)
    log(f"  📁 Markdown: processed/ (~{args.target_mb:.0f} MB)")
    log(f"  📝 Eval: config/eval_dataset.json ({args.num_eval} câu)")
    log("")
    log("  Chạy tiếp:")
    log("    python scripts/clean_markdown.py")
    log("    python scripts/chunk_md.py")
    log("    python scripts/build_embeddings.py")


if __name__ == "__main__":
    main()
