from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.env import load_project_env
from src.common.llm_service import openai_client, openai_model, openai_ready
from src.common.utils import load_json, save_json

GENERATOR_PROMPT = """Bạn là một chuyên gia thiết kế đề thi và đánh giá hệ thống RAG (Retrieval-Augmented Generation).
Hãy phân tích cấu trúc tài liệu và một số đoạn văn mẫu dưới đây để biên soạn một bộ câu hỏi đánh giá chất lượng cao gồm 3 nhóm câu hỏi sau:

1. **Global Questions (Câu hỏi toàn cục)** (Sinh ra 3 câu):
   - Yêu cầu phải tóm tắt thông tin trên diện rộng, so sánh, phân tích hoặc đối chiếu các chủ đề chính xuyên suốt toàn bộ tập tài liệu.
   - Không được hỏi hời hợt kiểu định nghĩa hoặc chỉ hỏi về 1 đoạn văn. Câu hỏi phải bao quát được bức tranh toàn cảnh của tài liệu.
   - Ví dụ: "Tóm tắt các chủ đề chính về... và sự phát triển của..." hoặc "So sánh các phương pháp/quan điểm... được nhắc tới trong tài liệu".

2. **Multi-hop Questions (Câu hỏi suy luận đa bước)** (Sinh ra 2 câu):
   - Yêu cầu phải kết nối thông tin giữa các thực thể hoặc sự kiện nằm ở các tài liệu hoặc phân đoạn khác nhau (Ví dụ: Thực thể A liên quan đến B ở tài liệu X, B liên quan đến C ở tài liệu Y. Câu hỏi sẽ hỏi mối liên kết giữa A và C, hoặc bắt so sánh tính chất/mối quan hệ giữa A và C).
   - Câu hỏi cần chỉ rõ tên thực thể cụ thể để làm điểm neo trích xuất.

3. **Local Questions (Câu hỏi cục bộ)** (Sinh ra 2 câu):
   - Yêu cầu thông tin chi tiết nằm cụ thể trong 1 hoặc 2 đoạn văn, có từ khóa thực thể rõ ràng.

Thông tin tài liệu:
[Cấu trúc các mục tiêu đề trong tài liệu]:
{structure}

[Một số đoạn văn tiêu biểu]:
{sample_chunks}

Bạn PHẢI trả về kết quả dưới dạng một mảng JSON (chứa đúng 7 câu hỏi như trên) với cấu trúc chính xác như sau:
[
  {{
    "question": "Nội dung câu hỏi (sử dụng ngôn ngữ trùng với ngôn ngữ của tài liệu nguồn)...",
    "ground_truth": "Câu trả lời mẫu (Ground Truth) cực kỳ chi tiết, đầy đủ ý chính xác dựa trên tài liệu để đối chiếu...",
    "type": "global" 
  }},
  {{
    "question": "Nội dung câu hỏi...",
    "ground_truth": "Câu trả lời mẫu...",
    "type": "multi_hop"
  }},
  {{
    "question": "Nội dung câu hỏi...",
    "ground_truth": "Câu trả lời mẫu...",
    "type": "local"
  }}
]
Chú ý: Chỉ trả về chuỗi JSON thô, không kèm bất cứ định dạng markdown hay ký tự bao bọc khác.
"""

def main() -> None:
    print("=== BẮT ĐẦU SINH BỘ CÂU HỎI ĐÁNH GIÁ TỰ ĐỘNG BẰNG LLM ===")
    load_project_env()
    
    if not openai_ready():
        print("Error: API Key hoặc cấu hình LLM chưa sẵn sàng trong .env file.")
        sys.exit(1)
        
    client = openai_client()
    model_name = openai_model()
    
    processed_dir = ROOT / "processed"
    chunk_store_path = processed_dir / "chunk_store.json"
    document_store_path = processed_dir / "document_store.json"
    
    if not chunk_store_path.exists() or not document_store_path.exists():
        print("Error: Không tìm thấy dữ liệu đã phân mảnh tại processed/.")
        print("Vui lòng chạy script preprocess_new_dataset.py trước để chuẩn bị dữ liệu.")
        sys.exit(1)
        
    chunks = load_json(chunk_store_path, default=[]) or []
    documents = load_json(document_store_path, default=[]) or []
    
    if not chunks:
        print("Error: File chunk_store.json rỗng.")
        sys.exit(1)
        
    print(f"Đã load {len(chunks)} chunks và {len(documents)} tài liệu nguồn.")
    
    # 1. Trích xuất cấu trúc thư mục/tiêu đề để làm ngữ cảnh
    print("Đang trích xuất cấu trúc tiêu đề tài liệu...")
    structure_lines = []
    for doc in documents[:10]: # Giới hạn 10 tài liệu đầu để tránh tràn context
        doc_id = doc.get("doc_id", "")
        doc_title = doc.get("doc_title", "")
        sections = doc.get("sections", [])
        sec_titles = [s.get("section_title", "") for s in sections if s.get("section_title")]
        structure_lines.append(f"- Tài liệu: {doc_title} ({doc_id})")
        for st in sec_titles[:5]:
            structure_lines.append(f"  + {st}")
            
    structure_text = "\n".join(structure_lines)
    
    # 2. Lấy mẫu một số đoạn văn tiêu biểu phân bổ đều
    print("Đang lấy mẫu một số đoạn văn tiêu biểu...")
    sample_chunk_texts = []
    step = max(1, len(chunks) // 12)
    for i in range(0, len(chunks), step)[:12]:
        chunk = chunks[i]
        doc_title = chunk.get("doc_title", "")
        sec_title = chunk.get("section_title", "")
        text = chunk.get("text", "")
        sample_chunk_texts.append(f"[{doc_title} :: {sec_title}]\n{text}\n")
        
    sample_chunks_text = "\n".join(sample_chunk_texts)
    
    # 3. Tạo Prompt và gọi LLM
    print(f"Đang gọi LLM ({model_name}) để sinh bộ câu hỏi chất lượng cao...")
    prompt = GENERATOR_PROMPT.format(
        structure=structure_text,
        sample_chunks=sample_chunks_text
    )
    
    try:
        response = client.responses.create(
            model=model_name,
            instructions="You generate high quality evaluation dataset in strict JSON format based on the instructions.",
            input=prompt,
            max_output_tokens=1500,
            temperature=0.3
        )
        output_text = str(getattr(response, "output_text", "") or "").strip()
        
        # Làm sạch chuỗi JSON thô
        if output_text.startswith("```json"):
            output_text = output_text[7:]
        if output_text.endswith("```"):
            output_text = output_text[:-3]
        output_text = output_text.strip()
        
        # Parse JSON để kiểm tra tính hợp lệ
        dataset = json.loads(output_text)
        
        # Lưu vào tệp cấu hình mới
        output_path = ROOT / "config" / "eval_dataset_new.json"
        save_json(output_path, dataset)
        
        print("\n=== QUÁ TRÌNH SINH CÂU HỎI HOÀN TẤT THÀNH CÔNG ===")
        print(f"Đã sinh {len(dataset)} câu hỏi chất lượng cao thành công!")
        print(f"File bộ câu hỏi mới đã được lưu tại: {output_path.relative_to(ROOT)}")
        for i, q in enumerate(dataset, start=1):
            print(f"  [{i}] ({q['type'].upper()}): {q['question'][:60]}...")
            
    except Exception as e:
        print(f"\n[Error] Thất bại khi sinh bộ câu hỏi: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
