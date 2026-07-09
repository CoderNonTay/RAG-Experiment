import json
import shutil
import sys
from pathlib import Path

# Thêm root vào sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.storage_paths import store_path

def fix_json_file():
    file_path = store_path("metadata", ROOT / "storage")
    if not file_path.exists():
        print(f"[LỖI] Không tìm thấy file: {file_path}")
        return

    backup_path = file_path.with_name(file_path.name + ".corrupted")
    if not backup_path.exists():
        shutil.copy2(file_path, backup_path)
        print(f"[THÔNG TIN] Đã tạo file sao lưu gốc bị lỗi tại: {backup_path}")
    else:
        print(f"[THÔNG TIN] File sao lưu lỗi đã tồn tại: {backup_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    print(f"[THÔNG TIN] Đang phân tích file JSON ({len(content)} ký tự)...")
    
    # Thử parse bình thường trước
    try:
        data = json.loads(content)
        print("[THÀNH CÔNG] File JSON hoàn toàn hợp lệ, không cần sửa!")
        return
    except json.JSONDecodeError as e:
        print(f"[CẢNH BÁO] Phát hiện lỗi JSON tại ký tự {e.pos} (dòng {e.lineno}, cột {e.colno}): {e.msg}")
        error_pos = e.pos

    # Bắt đầu tìm kiếm ngược để sửa
    # Tìm kiếm các dấu đóng ngoặc nhọn '}' từ vị trí lỗi trở về trước
    search_start = min(error_pos, len(content) - 1)
    
    pos = search_start
    fixed = False
    attempts = 0
    
    while pos > 0:
        # Tìm ký tự '}' tiếp theo ngược về đầu
        pos = content.rfind('}', 0, pos)
        if pos == -1:
            break
            
        attempts += 1
        # Cắt chuỗi đến dấu '}' này và đóng mảng ']'
        candidate = content[:pos + 1] + "\n]"
        
        try:
            data = json.loads(candidate)
            # Parse thành công!
            print(f"[THÀNH CÔNG] Đã sửa lỗi thành công ở lần thử thứ {attempts}!")
            print(f"  - Vị trí cắt: {pos}")
            print(f"  - Số lượng record khôi phục được: {len(data)}")
            print(f"  - Kích thước mới: {len(candidate)} ký tự (cắt bỏ {len(content) - len(candidate)} ký tự bị lỗi ở cuối)")
            
            # Lưu lại file đã sửa
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(candidate)
            print(f"[THÔNG TIN] Đã ghi đè file đã sửa vào: {file_path}")
            fixed = True
            break
        except json.JSONDecodeError:
            # Nếu vẫn lỗi, lùi pos đi 1 để tìm dấu '}' trước đó nữa
            pos -= 1
            
    if not fixed:
        print("[LỖI] Không thể tự động sửa file JSON bằng phương pháp tìm kiếm ngược.")
        print("[THÔNG TIN] Thử khôi phục từ file backup cũ của hệ thống 'llm_metadata_store.old.json'...")
        old_backup = file_path.parent / "llm_metadata_store.old.json"
        if old_backup.exists():
            shutil.copy2(old_backup, file_path)
            print("[THÀNH CÔNG] Đã khôi phục file llm_metadata_store.json về trạng thái từ bản backup cũ (.old.json)!")
        else:
            print("[LỖI] Không tìm thấy cả file llm_metadata_store.old.json để khôi phục.")

if __name__ == "__main__":
    fix_json_file()
