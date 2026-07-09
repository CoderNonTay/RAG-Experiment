from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def safe_move(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    
    ensure_dir(dst.parent)
    try:
        # Nếu đích đã tồn tại, xóa trước khi ghi đè để tránh lỗi di chuyển
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        
        shutil.move(str(src), str(dst))
        print(f"  [Di chuyển] {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")
        return True
    except Exception as e:
        print(f"  [Lỗi] Không thể di chuyển {src.name}: {e}")
        return False

def main() -> None:
    print("=== BẮT ĐẦU QUÁ TRÌNH SAO LƯU VÀ LƯU TRỮ DỮ LIỆU CŨ (2WIKI) ===")
    
    archive_root = ROOT / "storage" / "archive" / "2wiki"
    ensure_dir(archive_root)
    
    # 1. Di chuyển dữ liệu thô (raw JSON)
    raw_json = ROOT / "raw" / "2wiki_validation.json"
    if raw_json.exists():
        safe_move(raw_json, archive_root / "raw" / "2wiki_validation.json")
    
    # 2. Di chuyển các file markdown thô từ processed/ sang raw_markdown/
    processed_dir = ROOT / "processed"
    if processed_dir.exists():
        markdown_files = list(processed_dir.glob("wikipedia_2wiki_*.md"))
        if markdown_files:
            print(f"Đang di chuyển {len(markdown_files)} file markdown thô từ processed/ sang archive...")
            for f in markdown_files:
                safe_move(f, archive_root / "raw_markdown" / f.name)
    
    # 3. Di chuyển các file sạch và log từ cleaned/
    cleaned_dir = ROOT / "cleaned"
    if cleaned_dir.exists():
        cleaned_md = list(cleaned_dir.glob("wikipedia_2wiki_*.md"))
        cleaning_log = cleaned_dir / "cleaning_log.jsonl"
        
        if cleaned_md or cleaning_log.exists():
            print(f"Đang di chuyển các file làm sạch từ cleaned/ sang archive...")
            for f in cleaned_md:
                safe_move(f, archive_root / "cleaned" / f.name)
            if cleaning_log.exists():
                safe_move(cleaning_log, archive_root / "cleaned" / "cleaning_log.jsonl")
                
    # 4. Di chuyển các runtime stores (documents, graph, light_rag, naive_rag, metadata)
    stores_dir = ROOT / "storage" / "stores"
    if stores_dir.exists():
        print("Đang di chuyển các runtime stores sang archive...")
        for subdir in stores_dir.iterdir():
            if subdir.is_dir() and subdir.name != "archive":
                safe_move(subdir, archive_root / "stores" / subdir.name)
                # Tạo lại thư mục rỗng để sẵn sàng nhận dữ liệu mới
                ensure_dir(subdir)
                
    # 5. Di chuyển traces
    traces_dir = ROOT / "storage" / "traces"
    if traces_dir.exists():
        trace_files = [f for f in traces_dir.iterdir() if f.is_file()]
        if trace_files:
            print(f"Đang di chuyển {len(trace_files)} file traces sang archive...")
            for f in trace_files:
                safe_move(f, archive_root / "traces" / f.name)
                
    # 6. Di chuyển reports
    reports_dir = ROOT / "storage" / "reports"
    if reports_dir.exists():
        report_files = [f for f in reports_dir.iterdir() if f.is_file() and f.name != "cleaning_log.jsonl"]
        if report_files:
            print(f"Đang di chuyển {len(report_files)} file reports sang archive...")
            for f in report_files:
                safe_move(f, archive_root / "reports" / f.name)

    # Đảm bảo các thư mục làm việc chính tồn tại rỗng
    ensure_dir(ROOT / "raw")
    ensure_dir(ROOT / "cleaned")
    ensure_dir(ROOT / "processed")
    ensure_dir(ROOT / "storage" / "stores")
    ensure_dir(ROOT / "storage" / "traces")
    ensure_dir(ROOT / "storage" / "reports")
    
    print("=== QUÁ TRÌNH LƯU TRỮ HOÀN TẤT THÀNH CÔNG ===")
    print(f"Toàn bộ tài nguyên cũ đã được lưu trữ an toàn tại: {archive_root.relative_to(ROOT)}")
    print("Các thư mục raw/, cleaned/, processed/ và các thư mục runtime stores đã được dọn trống để sẵn sàng tiếp nhận dữ liệu mới.")

if __name__ == "__main__":
    main()
