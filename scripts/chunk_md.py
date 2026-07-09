from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.common.utils import project_root
from src.data.markdown_chunker import resolve_markdown_input_dir, run_markdown_chunking


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chunk cleaned Markdown papers into JSON storage.")
    parser.add_argument("--input", default="cleaned", help="Input directory with Markdown files.")
    parser.add_argument("--output", default="storage", help="Output directory for JSON stores.")
    parser.add_argument("--no-adaptive", action="store_true", help="Disable metric-driven adaptive chunking.")
    return parser.parse_args()


def format_top_docs(top_docs: list[tuple[str, int]]) -> list[str]:
    return [f"{doc_id}: {count}" for doc_id, count in top_docs]


def main() -> None:
    args = parse_args()
    root = project_root()
    requested_input = Path(args.input)
    if not requested_input.is_absolute():
        requested_input = root / requested_input

    resolved_input = resolve_markdown_input_dir(args.input, root_dir=root)
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    if resolved_input != requested_input:
        print(f"Input directory '{requested_input}' is not available. Falling back to '{resolved_input}'.")

    summary = run_markdown_chunking(resolved_input, output_dir, adaptive=not args.no_adaptive)

    print("Chunked markdown successfully.")
    print(f"- Input dir: {summary['input_dir']}")
    print(f"- Output dir: {summary['output_dir']}")
    print(f"- Document store: {summary['document_store_path']}")
    print(f"- Paragraph store: {summary['paragraph_store_path']}")
    print(f"- Chunk store: {summary['chunk_store_path']}")
    print(f"- Trace file: {summary['trace_path']}")
    print(f"- Documents: {summary['document_count']}")
    print(f"- Sections: {summary['section_count']}")
    print(f"- Paragraphs: {summary['paragraph_count']}")
    print(f"- Chunks: {summary['chunk_count']}")
    print(f"- Avg words/chunk: {summary['avg_words_per_chunk']}")
    print(f"- Min words/chunk: {summary['min_words_per_chunk']}")
    print(f"- Max words/chunk: {summary['max_words_per_chunk']}")
    print("- Top 5 documents by chunk count:")
    for line in format_top_docs(summary["top_docs_by_chunk_count"]):
        print(f"  - {line}")


if __name__ == "__main__":
    main()
