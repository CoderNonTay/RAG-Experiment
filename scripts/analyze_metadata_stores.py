import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.storage_paths import store_path


def analyze_file(name, path: Path):
    if not path.exists():
        print(f"  - {name}: Không tồn tại")
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Thử parse trực tiếp
        try:
            data = json.loads(content)
            empty_relations = sum(1 for r in data if not r.get("metadata", {}).get("relations"))
            print(f"  - {name}:")
            print(f"    + Đường dẫn: {path.name}")
            print(f"    + Kích thước: {len(content)} bytes")
            print(f"    + Tổng số records: {len(data)}")
            print(f"    + Số records có relations rỗng ([]): {empty_relations}")
            return data
        except json.JSONDecodeError as e:
            print(f"  - {name} ({path.name}): LỖI JSON tại ký tự {e.pos} (dòng {e.lineno}, cột {e.colno})")
            
            # Thử sửa lỗi trong bộ nhớ để đếm số record thực tế có thể khôi phục
            pos = min(e.pos, len(content) - 1)
            fixed_data = None
            while pos > 0:
                pos = content.rfind('}', 0, pos)
                if pos == -1:
                    break
                candidate = content[:pos + 1] + "\n]"
                try:
                    fixed_data = json.loads(candidate)
                    break
                except json.JSONDecodeError:
                    pos -= 1
            
            if fixed_data is not None:
                empty_relations = sum(1 for r in fixed_data if not r.get("metadata", {}).get("relations"))
                print(f"    + [Phục hồi thử nghiệm thành công]")
                print(f"    + Số records khôi phục được: {len(fixed_data)}")
                print(f"    + Số records khôi phục được có relations rỗng ([]): {empty_relations}")
                return fixed_data
            else:
                print(f"    + [Không thể tự phục hồi thử nghiệm]")
                return None
    except Exception as exc:
        print(f"  - {name}: Lỗi khi đọc file: {exc}")
        return None

def main():
    print("=== PHÂN TÍCH SO SÁNH CÁC FILE METADATA STORE ===")
    
    storage = ROOT / "storage"
    metadata_path = store_path("metadata", storage)

    current = metadata_path
    corrupted = metadata_path.parent / "llm_metadata_store.json.corrupted"
    old = metadata_path.parent / "llm_metadata_store.old.json"
    
    data_current = analyze_file("1. File hiện tại (đã sửa và đang chạy)", current)
    print()
    data_corrupted = analyze_file("2. File lỗi gốc trước khi sửa (.corrupted)", corrupted)
    print()
    data_old = analyze_file("3. File backup cũ của hệ thống (.old.json)", old)
    print()
    
    # Phân tích logic reenrichment
    if data_current:
        print("=== PHÂN TÍCH LOGIC CHẠY LẠI (--only-missing-relations) ===")
        # Load chunk_store để biết tổng số chunk
        chunks_path = store_path("chunks", storage)
        if chunks_path.exists():
            try:
                with open(chunks_path, "r", encoding="utf-8") as f:
                    chunks = json.load(f)
                print(f"Tổng số chunk trong hệ thống (chunk_store.json): {len(chunks)}")
                
                # Tính toán số chunk cần chạy lại
                existing_by_chunk = {r["chunk_id"]: r for r in data_current if r.get("chunk_id")}
                
                to_process = 0
                missing_in_store = 0
                empty_relations_trigger = 0
                
                for chunk in chunks:
                    chunk_id = str(chunk.get("chunk_id", "")).strip()
                    if chunk_id not in existing_by_chunk:
                        to_process += 1
                        missing_in_store += 1
                    else:
                        metadata = existing_by_chunk[chunk_id].get("metadata", {})
                        relations = metadata.get("relations")
                        # Logic: metadata_needs_relation_reenrichment
                        if not isinstance(metadata, dict) or not isinstance(relations, list) or not relations:
                            to_process += 1
                            empty_relations_trigger += 1
                        else:
                            # Check shape
                            from src.metadata_enrichment.relation_utils import relation_has_usable_shape
                            if any(not relation_has_usable_shape(rel) for rel in relations):
                                to_process += 1
                                empty_relations_trigger += 1
                                
                print(f"Số lượng chunk sẽ bị quét để chạy lại: {to_process}")
                print(f"  - Do chưa có bất kỳ metadata nào trong store: {missing_in_store}")
                print(f"  - Do đã có metadata nhưng relations rỗng hoặc lỗi định dạng: {empty_relations_trigger}")
                print("\n[KẾT LUẬN] Nếu số lượng 'relations rỗng' lớn, hệ thống sẽ chạy lại tất cả các chunk này.")
                print("Mỗi lần chạy lại, nếu mô hình vẫn không tìm thấy quan hệ (relations rỗng),")
                print("thì ở lần chạy sau nó vẫn tiếp tục bị quét và chạy lại từ đầu!")
            except Exception as e:
                print(f"Không thể phân tích logic chạy lại do lỗi đọc chunk_store: {e}")

if __name__ == "__main__":
    main()
