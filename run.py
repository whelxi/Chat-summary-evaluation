import time
import json
import sys
import os
from typing import List, Dict
from tqdm import tqdm
from unittest.mock import MagicMock
from openai import OpenAI

# ==========================================
# 1. CẤU HÌNH & RATE LIMITER
# ==========================================
API_KEY = ""  # <--- KEY CỦA BẠN
MAX_SAMPLES = None  # Set số lượng (VD: 5) nếu muốn test nhanh, để None để chạy hết
REQUESTS_PER_MINUTE = 10
DELAY_PER_REQUEST = 60.0 / REQUESTS_PER_MINUTE + 1.0


class RateLimitedClient:
    """Wrapper để kiểm soát tốc độ gọi API"""

    def __init__(self, original_client):
        self.client = original_client
        self.last_request_time = 0
        self.chat = self  # Mock structure
        self.completions = self

    def create(self, *args, **kwargs):
        elapsed = time.time() - self.last_request_time
        if elapsed < DELAY_PER_REQUEST:
            sleep_time = DELAY_PER_REQUEST - elapsed
            time.sleep(sleep_time)

        try:
            response = self.client.chat.completions.create(*args, **kwargs)
            self.last_request_time = time.time()
            return response
        except Exception as e:
            print(f"❌ Lỗi API: {e}")
            # Trả về đối tượng giả lập lỗi để không crash luồng
            raise e


# ==========================================
# 2. MOCK CONFIG & IMPORT
# ==========================================
# Tạo mock config module trước khi import ai_summary_new
mock_config = MagicMock()
mock_config.Config.SEALION_API_KEY = API_KEY
mock_config.Config.SEALION_BASE_URL = "https://api.sea-lion.ai/v1"
sys.modules["config"] = mock_config

try:
    # Import file ai_summary_new.py (đổi tên import nếu tên file thực tế khác)
    import ai_summary_new as ai_summary
    from evaluate_h import VietnameseSummaryEvaluator, SystemConfig, print_detailed_report
except ImportError as e:
    print(f"❌ Thiếu file: {e}. Hãy đảm bảo các file .py nằm cùng thư mục.")
    sys.exit(1)

# ==========================================
# 3. SETUP CLIENT & SYSTEM
# ==========================================
real_client = OpenAI(api_key=API_KEY, base_url="https://api.sea-lion.ai/v1")
safe_client = RateLimitedClient(real_client)

# Khởi tạo hệ thống và Inject Client đã Rate-Limit
ai_system = ai_summary.SeaLionDialogueSystem()
ai_system.client = safe_client


# ==========================================
# 4. HÀM HỖ TRỢ
# ==========================================
def parse_dialogue_to_list(dialogue_str: str) -> List[Dict]:
    """Chuyển string dialogue thành List[Dict]"""
    lines = dialogue_str.strip().split('\n')
    chat_history = []
    for line in lines:
        if ':' in line:
            parts = line.split(':', 1)
            speaker = parts[0].strip()
            text = parts[1].strip()
            chat_history.append({"speaker": speaker, "text": text})
    return chat_history


def load_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


# ==========================================
# 5. LUỒNG CHẠY CHÍNH
# ==========================================
def main():
    print("🚀 Bắt đầu Benchmark: Normal vs Paper Version (Rate Limit: 10 req/min)")

    # 1. Load dữ liệu
    data = load_data('data.json')
    if MAX_SAMPLES:
        data = data[:MAX_SAMPLES]
        print(f"⚠️ Chạy thử nghiệm trên {len(data)} mẫu.")

    results_normal = []
    results_paper = []

    # 2. Chạy Generation
    print("\n📝 Đang sinh tóm tắt...")

    # Dùng tqdm để hiện thanh tiến trình
    for item in tqdm(data, desc="Processing"):
        dialogue = item['dialogue']
        chat_list = parse_dialogue_to_list(dialogue)

        # --- A. Normal Version (Simple) ---
        try:
            # simple_process chỉ tốn 1 request
            summary_norm = ai_system.simple_process(chat_list)
        except Exception as e:
            summary_norm = f"Error: {str(e)}"
        results_normal.append(summary_norm)

        # --- B. Paper Version (Pipeline) ---
        try:
            # process tốn khoảng 4 request (Normalize -> Coref -> Topic -> Summary)
            # RateLimitedClient sẽ tự động pause giữa các bước này
            summary_paper = ai_system.process(chat_list)
        except Exception as e:
            summary_paper = f"Error: {str(e)}"
        results_paper.append(summary_paper)

    # 3. Chạy Đánh giá (Evaluate)
    print("\n⚖️ Đang chạy hệ thống chấm điểm evaluate_h.py...")

    eval_config = SystemConfig(
        ollama_enabled=False,
        use_llm_judge=False,
        cache_enabled=True
    )
    evaluator = VietnameseSummaryEvaluator(eval_config)

    # Đánh giá Normal Version
    print("\n🔵 KẾT QUẢ: NORMAL VERSION (Fast/Simple)")
    eval_results_normal = evaluator.evaluate_batch(data, results_normal)
    print_detailed_report(eval_results_normal)

    # Đánh giá Paper Version
    print("\n🟠 KẾT QUẢ: PAPER VERSION (Deep Pipeline)")
    eval_results_paper = evaluator.evaluate_batch(data, results_paper)
    print_detailed_report(eval_results_paper)

    # 4. Lưu file so sánh
    comparison = {
        "normal_version": eval_results_normal,
        "paper_version": eval_results_paper
    }
    with open("benchmark_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    print("\n✅ Đã lưu kết quả chi tiết vào 'benchmark_comparison.json'")


if __name__ == "__main__":
    if "SK-" in API_KEY.upper() and len(API_KEY) < 10:
        print("❌ Lỗi: Có vẻ bạn chưa điền API KEY đúng vào file script.")
    else:
        main()