from pathlib import Path
from bs4 import BeautifulSoup
import re


RAW_DIR = Path("raw")
PROCESSED_DIR = Path("processed")


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_html_file(html_path: Path) -> str:
    html = html_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")

    # Bỏ các phần không cần
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    lines = []

    # Lấy heading và paragraph
    for tag in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        text = clean_text(tag.get_text(" "))

        if not text:
            continue

        # Bỏ dòng quá ngắn, trừ heading
        if tag.name in ["p", "li"] and len(text.split()) < 5:
            continue

        if tag.name == "h1":
            lines.append(f"\n# {text}\n")
        elif tag.name == "h2":
            lines.append(f"\n## {text}\n")
        elif tag.name == "h3":
            lines.append(f"\n### {text}\n")
        else:
            lines.append(text)

    return "\n\n".join(lines)


def main():
    PROCESSED_DIR.mkdir(exist_ok=True)

    html_files = list(RAW_DIR.glob("*.html"))

    if not html_files:
        print("Không tìm thấy file .html nào trong folder raw/")
        return

    for html_path in html_files:
        print(f"Đang xử lý: {html_path.name}")

        extracted_text = extract_html_file(html_path)

        output_path = PROCESSED_DIR / f"{html_path.stem}.md"
        output_path.write_text(extracted_text, encoding="utf-8")

        print(f"Đã lưu: {output_path}")

    print("\nXong. Hãy mở folder processed/ để kiểm tra file txt.")


if __name__ == "__main__":
    main()