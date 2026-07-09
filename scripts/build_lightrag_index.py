import argparse
import sys
import time
from pathlib import Path

# Reconfigure stdout/stderr to UTF-8 cho tiếng Việt trên Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Thêm dự án vào sys.path để import các module trong src
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metadata_enrichment.lightrag_profiler import build_lightrag_profiles

def main():
    parser = argparse.ArgumentParser(
        description="Tạo hồ sơ thực thể/quan hệ (Key-Value) và xây dựng Vector Index cho LightRAG."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Số lượng luồng xử lý LLM song song (Mặc định: 5)"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Không sử dụng các kết quả cũ, build lại từ đầu."
    )
    parser.add_argument(
        "--storage-dir",
        type=str,
        default=None,
        help="Đường dẫn tùy chọn tới thư mục storage."
    )
    parser.add_argument(
        "--min-llm-citations",
        type=int,
        default=15,
        help="Số trích dẫn tối thiểu để thực thể được profile bằng LLM (Mặc định: 15)"
    )
    parser.add_argument(
        "--min-llm-relation-citations",
        type=int,
        default=8,
        help="Số bằng chứng tối thiểu để quan hệ được profile bằng LLM (Mặc định: 8)"
    )
    
    args = parser.parse_args()
    
    start_time = time.time()
    print("=================================================================")
    print("   BẮT ĐẦU XÂY DỰNG HỒ SƠ & VECTOR INDEX CHO LIGHTRAG chuẩn      ")
    print("=================================================================")
    
    try:
        result = build_lightrag_profiles(
            storage_dir=args.storage_dir,
            workers=args.workers,
            resume=not args.no_resume,
            min_llm_citations=args.min_llm_citations,
            min_llm_relation_citations=args.min_llm_relation_citations
        )
        
        elapsed = time.time() - start_time
        print("\n=================================================================")
        print("   XÂY DỰNG HOÀN TẤT THÀNH CÔNG")
        print(f"   - Tổng số thực thể đã profile: {result['num_entities']}")
        print(f"   - Tổng số mối quan hệ đã profile: {result['num_relations']}")
        print(f"   - Tổng thời gian thực hiện: {elapsed:.2f} giây")
        print("=================================================================")
        
    except Exception as e:
        print(f"\n[Lỗi nghiêm trọng] Quá trình xây dựng thất bại: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
