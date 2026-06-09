from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.common.utils import project_root
from src.data.markdown_cleaner import clean_markdown_directory


def main() -> None:
    root = project_root()
    source_dir = root / "processed"
    target_dir = root / "cleaned"

    result = clean_markdown_directory(source_dir, target_dir)
    print("Cleaned markdown files successfully.")
    print(f"- Source dir: {source_dir}")
    print(f"- Target dir: {target_dir}")
    print(f"- Cleaned lines: {result['cleaned_line_count']}")
    print(f"- Log file: {result['log_path']}")
    for summary in result["file_summaries"]:
        print(f"  - {summary['file_name']}: {summary['cleaned_count']} line(s) cleaned")


if __name__ == "__main__":
    main()
