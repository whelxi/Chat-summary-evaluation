import json
import numpy as np


def audit_ground_truth(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    reports = []

    for item in data:
        diag = item['dialogue']
        summ = item['summary']

        # 1. Tính Tỉ lệ nén (Càng thấp càng tinh gọn, nhưng quá thấp sẽ mất ý)
        comp_ratio = len(summ) / len(diag)

        # 2. Tính Vocabulary Overlap (Độ đa dạng từ vựng)
        diag_words = set(diag.lower().split())
        summ_words = set(summ.lower().split())
        overlap = len(summ_words.intersection(diag_words)) / len(summ_words) if summ_words else 0

        # 3. Kiểm tra các thực thể (Entity check - cơ bản)
        # Tìm các số liệu trong dialogue xem có xuất hiện trong summary không
        numbers_in_diag = set([s for s in diag.split() if s.isdigit()])
        numbers_in_summ = set([s for s in summ.split() if s.isdigit()])
        entity_recall = len(numbers_in_summ.intersection(numbers_in_diag)) / len(
            numbers_in_diag) if numbers_in_diag else 1.0

        reports.append({
            "id": item['id'],
            "comp_ratio": comp_ratio,
            "overlap": overlap,
            "entity_recall": entity_recall
        })

    # Tổng hợp kết quả
    avg_comp = np.mean([r['comp_ratio'] for r in reports])
    avg_overlap = np.mean([r['overlap'] for r in reports])

    print("--- BÁO CÁO CHẤT LƯỢNG GROUND-TRUTH ---")
    print(f"1. Tỉ lệ nén trung bình: {avg_comp:.2f} (Lý tưởng: 0.15 - 0.35)")
    if 0.15 <= avg_comp <= 0.35:
        print("   => Đạt: Độ dài tóm tắt chuẩn rất chuyên nghiệp.")
    else:
        print("   => Cảnh báo: Tóm tắt có thể hơi dài hoặc quá ngắn.")

    print(f"2. Độ trùng lặp từ vựng: {avg_overlap:.2f} (Lý tưởng: 0.5 - 0.8)")
    if avg_overlap > 0.9:
        print("   => Cảnh báo: Ground-truth có dấu hiệu copy-paste nguyên văn.")
    else:
        print("   => Đạt: Có sự diễn đạt lại (paraphrasing) bằng ngôn ngữ tự nhiên.")

    print(f"3. Kiểm tra lỗi nghiêm trọng:")
    outliers = [r['id'] for r in reports if r['comp_ratio'] > 0.6]
    if outliers:
        print(f"   - Các mẫu ID {outliers} đang quá dài (trên 60% bản gốc).")
    else:
        print("   - Không có mẫu nào bị quá dài.")


audit_ground_truth('data.json')