"""
evaluate_json.py
Hệ thống đánh giá tóm tắt chat tiếng Việt - Phiên bản tối ưu cho dữ liệu JSON
Tích hợp đầy đủ metrics và hỗ trợ đánh giá batch từ file JSON
"""

import os
import sys
import subprocess
import importlib
import json
import numpy as np
import warnings
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import hashlib
import pickle

warnings.filterwarnings('ignore')


# ========== TỰ ĐỘNG CÀI ĐẶT THƯ VIỆN ==========
def install_required_packages():
    """Tự động cài đặt các package cần thiết"""
    required_packages = [
        'numpy',
        'scikit-learn',
        'nltk',
        'rouge-score',
        'sentence-transformers',
        'torch',
        'transformers',
        'requests',
        'tqdm'
    ]

    print("🔍 Kiểm tra và cài đặt thư viện cần thiết...")
    installed = []
    for package in required_packages:
        try:
            importlib.import_module(package.replace('-', '_').split('<')[0])
            installed.append(f"✓ {package}")
        except ImportError:
            print(f"  📦 Đang cài đặt {package}...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package, "--quiet"])
                installed.append(f"✓ {package} (vừa cài đặt)")
            except:
                installed.append(f"✗ {package} (thất bại)")

    print("\n".join(["  " + msg for msg in installed]))


# Chạy cài đặt tự động
install_required_packages()

# ========== IMPORT SAU KHI CÀI ĐẶT ==========
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util
import torch
import requests
from tqdm import tqdm


# ========== CẤU HÌNH HỆ THỐNG ==========
@dataclass
class SystemConfig:
    """Cấu hình hệ thống đánh giá"""
    # Ollama Configuration
    ollama_enabled: bool = False  # Tắt mặc định để chạy nhanh
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"

    # Model Configuration
    sbert_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"

    # Evaluation Configuration
    cache_enabled: bool = True
    cache_dir: str = "./evaluation_cache"

    # Metrics Configuration
    use_lexical: bool = True
    use_semantic: bool = True
    use_context: bool = True
    use_llm_judge: bool = False  # Tắt mặc định

    # Output Configuration
    save_detailed_results: bool = True
    output_format: str = "json"  # json, csv, both


# ========== LỚP OLLAMA JUDGE (TÙY CHỌN) ==========
class OllamaJudge:
    """Tích hợp Ollama cho LLM-as-a-judge (tùy chọn)"""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.base_url = config.ollama_base_url
        self.model = config.ollama_model

    def evaluate_summary(self, context: str, reference: str, candidate: str) -> Dict:
        """Đánh giá tóm tắt bằng Ollama"""
        if not self.config.ollama_enabled:
            return {}

        prompt = f"""
        Bạn là trọng tài đánh giá chất lượng tóm tắt chat tiếng Việt.

        CUỘC HỘI THOẠI GỐC:
        {context[:1500]}

        TÓM TẮT CHUẨN (THAM KHẢO):
        {reference}

        TÓM TẮT CẦN ĐÁNH GIÁ:
        {candidate}

        Hãy đánh giá chất lượng tóm tắt cần đánh giá theo thang điểm 1-5:
        1. Độ chính xác (có thông tin sai không?)
        2. Độ đầy đủ (có thiếu thông tin quan trọng không?)
        3. Độ mạch lạc (câu văn có trôi chảy không?)
        4. Độ súc tích (có quá dài dòng không?)

        Trả về kết quả dưới dạng JSON:
        {{
            "accuracy_score": số_từ_1_đến_5,
            "completeness_score": số_từ_1_đến_5,
            "coherence_score": số_từ_1_đến_5,
            "conciseness_score": số_từ_1_đến_5,
            "overall_score": số_từ_1_đến_5,
            "strengths": ["điểm_mạnh_1", "điểm_mạnh_2"],
            "weaknesses": ["điểm_yếu_1", "điểm_yếu_2"]
        }}
        """

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1}
                },
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                import re
                json_match = re.search(r'\{.*\}', result.get("response", ""), re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
        except:
            pass

        return {}


# ========== LỚP ĐÁNH GIÁ CHÍNH ==========
class VietnameseSummaryEvaluator:
    """Hệ thống đánh giá tóm tắt tiếng Việt"""

    def __init__(self, config: SystemConfig = None):
        self.config = config or SystemConfig()
        self.ollama_judge = OllamaJudge(self.config) if self.config.ollama_enabled else None

        # Khởi tạo models
        self._initialize_models()

        # Khởi tạo cache
        self.cache_dir = Path(self.config.cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def _initialize_models(self):
        """Khởi tạo các models cần thiết"""
        print("🔄 Đang khởi tạo models...")

        # Tải dữ liệu NLTK
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except:
            nltk.download('punkt', quiet=True)
            nltk.download('punkt_tab', quiet=True)

        # Khởi tạo ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL', 'rougeLsum'],
            use_stemmer=False  # Không dùng stemmer cho tiếng Việt
        )

        # Khởi tạo Sentence Transformer
        try:
            self.sbert_model = SentenceTransformer(self.config.sbert_model_name)
        except Exception as e:
            print(f"⚠️  Không thể tải SBERT model: {e}")
            self.sbert_model = None

        print("✅ Khởi tạo models hoàn tất")

    def _preprocess_text(self, text: str) -> str:
        """Tiền xử lý text tiếng Việt"""
        if not text or not isinstance(text, str):
            return ""

        # Chuẩn hóa khoảng trắng
        import re
        text = re.sub(r'\s+', ' ', text.strip())
        return text

    def _get_cache_key(self, text1: str, text2: str, metric_type: str) -> str:
        """Tạo key cho cache"""
        combined = f"{text1[:100]}{text2[:100]}{metric_type}"
        return hashlib.md5(combined.encode()).hexdigest()

    # ========== CÁC PHƯƠNG THỨC ĐÁNH GIÁ ==========

    def evaluate_lexical(self, reference: str, candidate: str) -> Dict:
        """Đánh giá lexical overlap"""
        results = {}

        # Tính ROUGE scores
        rouge_scores = self.rouge_scorer.score(reference, candidate)

        for metric in ['rouge1', 'rouge2', 'rougeL']:
            results[f"{metric}_precision"] = rouge_scores[metric].precision
            results[f"{metric}_recall"] = rouge_scores[metric].recall
            results[f"{metric}_f1"] = rouge_scores[metric].fmeasure

        # Tính word overlap đơn giản
        ref_words = set(reference.lower().split())
        cand_words = set(candidate.lower().split())

        if ref_words:
            overlap = ref_words.intersection(cand_words)
            precision = len(overlap) / len(cand_words) if cand_words else 0
            recall = len(overlap) / len(ref_words)
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            results["word_overlap_precision"] = precision
            results["word_overlap_recall"] = recall
            results["word_overlap_f1"] = f1
            results["word_overlap_count"] = len(overlap)

        return results

    def evaluate_semantic(self, reference: str, candidate: str) -> Dict:
        """Đánh giá semantic similarity"""
        results = {}

        # Kiểm tra cache
        cache_key = self._get_cache_key(reference, candidate, "semantic")
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        if self.config.cache_enabled and cache_file.exists():
            with open(cache_file, 'rb') as f:
                return pickle.load(f)

        # 1. Cosine similarity với TF-IDF
        try:
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform([reference, candidate])
            cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            results["tfidf_cosine"] = float(cosine_sim)
        except:
            results["tfidf_cosine"] = 0.0

        # 2. Sentence-BERT similarity
        if self.sbert_model:
            try:
                ref_embedding = self.sbert_model.encode(reference, convert_to_tensor=True)
                cand_embedding = self.sbert_model.encode(candidate, convert_to_tensor=True)
                sbert_sim = util.pytorch_cos_sim(ref_embedding, cand_embedding).item()
                results["sbert_similarity"] = float(sbert_sim)
            except:
                results["sbert_similarity"] = 0.0

        # 3. Jaccard similarity
        ref_words = set(reference.lower().split())
        cand_words = set(candidate.lower().split())

        if ref_words or cand_words:
            intersection = ref_words.intersection(cand_words)
            union = ref_words.union(cand_words)
            jaccard = len(intersection) / len(union) if union else 0
            results["jaccard_similarity"] = float(jaccard)

        # Lưu cache
        if self.config.cache_enabled:
            with open(cache_file, 'wb') as f:
                pickle.dump(results, f)

        return results

    def evaluate_context(self, context: str, candidate: str) -> Dict:
        """Đánh giá dựa trên ngữ cảnh (context)"""
        results = {}

        if not self.sbert_model:
            return results

        # Tách context thành các câu
        sentences = nltk.sent_tokenize(context)
        if not sentences:
            return results

        try:
            # Encode tất cả câu context
            context_embeddings = self.sbert_model.encode(sentences, convert_to_tensor=True)
            candidate_embedding = self.sbert_model.encode(candidate, convert_to_tensor=True)

            # Tính similarity với từng câu context
            similarities = []
            for ctx_emb in context_embeddings:
                sim = util.pytorch_cos_sim(candidate_embedding, ctx_emb.unsqueeze(0)).item()
                similarities.append(sim)

            if similarities:
                results["context_max_similarity"] = float(max(similarities))
                results["context_avg_similarity"] = float(np.mean(similarities))
                results["context_min_similarity"] = float(min(similarities))

                # Coverage: số câu có similarity > 0.5
                coverage = sum(1 for s in similarities if s > 0.5) / len(similarities)
                results["context_coverage"] = float(coverage)
        except:
            pass

        return results

    def evaluate_llm_judge(self, context: str, reference: str, candidate: str) -> Dict:
        """Đánh giá bằng LLM (Ollama)"""
        if not self.config.use_llm_judge or not self.ollama_judge:
            return {}

        return self.ollama_judge.evaluate_summary(context, reference, candidate)

    def calculate_aggregate_scores(self, metrics: Dict) -> Dict:
        """Tính aggregate scores từ các metrics"""
        aggregates = {}

        # Lexical aggregate (trung bình ROUGE F1)
        rouge_f1_scores = [v for k, v in metrics.items() if k.endswith('_f1') and 'rouge' in k]
        if rouge_f1_scores:
            aggregates["lexical_aggregate"] = float(np.mean(rouge_f1_scores))

        # Semantic aggregate
        semantic_keys = ['tfidf_cosine', 'sbert_similarity', 'jaccard_similarity']
        semantic_scores = [metrics.get(k, 0) for k in semantic_keys]
        if any(s > 0 for s in semantic_scores):
            aggregates["semantic_aggregate"] = float(np.mean([s for s in semantic_scores if s > 0]))

        # Context aggregate
        context_keys = ['context_avg_similarity', 'context_coverage']
        context_scores = [metrics.get(k, 0) for k in context_keys]
        if any(s > 0 for s in context_scores):
            aggregates["context_aggregate"] = float(np.mean([s for s in context_scores if s > 0]))

        # Overall score (weighted average)
        weights = {'lexical': 0.3, 'semantic': 0.4, 'context': 0.3}
        overall = 0
        weight_sum = 0

        for key, weight in weights.items():
            agg_key = f"{key}_aggregate"
            if agg_key in aggregates:
                overall += aggregates[agg_key] * weight
                weight_sum += weight

        if weight_sum > 0:
            aggregates["overall_score"] = overall / weight_sum

        return aggregates

    # ========== PHƯƠNG THỨC CHÍNH ==========

    def evaluate_single(self, dialogue: str, reference_summary: str,
                        generated_summary: str) -> Dict:
        """
        Đánh giá một mẫu đơn lẻ

        Args:
            dialogue: Đoạn chat gốc (dialogue)
            reference_summary: Bản tóm tắt chuẩn (summary)
            generated_summary: Bản tóm tắt được tạo ra

        Returns:
            Dictionary chứa tất cả scores
        """
        # Tiền xử lý
        dialogue = self._preprocess_text(dialogue)
        reference_summary = self._preprocess_text(reference_summary)
        generated_summary = self._preprocess_text(generated_summary)

        results = {
            "dialogue_length": len(dialogue),
            "reference_length": len(reference_summary),
            "generated_length": len(generated_summary),
            "compression_ratio": len(generated_summary) / max(len(dialogue), 1)
        }

        # 1. Lexical evaluation
        if self.config.use_lexical:
            lexical_results = self.evaluate_lexical(reference_summary, generated_summary)
            results.update(lexical_results)

        # 2. Semantic evaluation
        if self.config.use_semantic:
            semantic_results = self.evaluate_semantic(reference_summary, generated_summary)
            results.update(semantic_results)

        # 3. Context evaluation
        if self.config.use_context:
            context_results = self.evaluate_context(dialogue, generated_summary)
            results.update(context_results)

        # 4. LLM judge evaluation (tùy chọn)
        if self.config.use_llm_judge:
            llm_results = self.evaluate_llm_judge(dialogue, reference_summary, generated_summary)
            results["llm_judge"] = llm_results

        # 5. Aggregate scores
        aggregates = self.calculate_aggregate_scores(results)
        results.update(aggregates)

        return results

    def evaluate_batch(self, data: List[Dict], generated_summaries: List[str] = None) -> Dict:
        """
        Đánh giá batch từ dữ liệu JSON

        Args:
            data: Danh sách dictionary chứa dữ liệu (có keys: dialogue, summary)
            generated_summaries: Danh sách các bản tóm tắt được tạo ra (nếu không có thì dùng summary làm reference)

        Returns:
            Dictionary chứa kết quả đánh giá batch
        """
        print(f"📦 Đang đánh giá {len(data)} mẫu...")

        all_results = []

        for i, item in enumerate(tqdm(data, desc="Đánh giá")):
            # Lấy generated summary (nếu không có thì dùng reference summary)
            if generated_summaries and i < len(generated_summaries):
                generated = generated_summaries[i]
            else:
                generated = item.get("summary", "")

            # Đánh giá mẫu
            sample_result = self.evaluate_single(
                dialogue=item.get("dialogue", ""),
                reference_summary=item.get("summary", ""),
                generated_summary=generated
            )

            # Thêm metadata từ item gốc
            sample_result["id"] = item.get("id", i + 1)
            sample_result["topic"] = item.get("topic", "")
            sample_result["difficulty"] = item.get("difficulty", "")

            all_results.append(sample_result)

        # Tính statistics
        statistics = self._calculate_statistics(all_results)

        return {
            "timestamp": datetime.now().isoformat(),
            "total_samples": len(all_results),
            "statistics": statistics,
            "detailed_results": all_results
        }

    def _calculate_statistics(self, results: List[Dict]) -> Dict:
        """Tính statistics từ kết quả batch"""
        if not results:
            return {}

        # Lấy tất cả keys có giá trị số
        numeric_keys = set()
        for result in results:
            for key, value in result.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric_keys.add(key)

        stats = {}
        for key in numeric_keys:
            values = [r.get(key, 0) for r in results if key in r]
            if values:
                stats[f"{key}_mean"] = float(np.mean(values))
                stats[f"{key}_std"] = float(np.std(values))
                stats[f"{key}_min"] = float(np.min(values))
                stats[f"{key}_max"] = float(np.max(values))
                stats[f"{key}_median"] = float(np.median(values))

        return stats


# ========== TIỆN ÍCH XỬ LÝ FILE ==========
def load_json_data(filepath: str) -> List[Dict]:
    """Tải dữ liệu từ file JSON"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, dict):
            # Nếu là dict đơn lẻ, chuyển thành list
            data = [data]
        elif not isinstance(data, list):
            raise ValueError("Dữ liệu JSON phải là list hoặc dict")

        return data
    except Exception as e:
        print(f"❌ Lỗi khi tải file JSON: {e}")
        return []


def save_results(results: Dict, output_file: str = "evaluation_results.json"):
    """Lưu kết quả đánh giá"""
    output_path = Path(output_file)
    output_path.parent.mkdir(exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"💾 Đã lưu kết quả vào: {output_path}")


def print_detailed_report(results: Dict):
    """In báo cáo chi tiết"""
    if "detailed_results" not in results:
        return

    print("\n" + "=" * 80)
    print("📊 BÁO CÁO ĐÁNH GIÁ CHI TIẾT")
    print("=" * 80)

    # Thống kê tổng quan
    stats = results.get("statistics", {})

    print(f"\n📈 TỔNG QUAN ({results.get('total_samples', 0)} mẫu):")
    print(
        f"  • Điểm tổng hợp (overall_score): {stats.get('overall_score_mean', 0):.3f} ± {stats.get('overall_score_std', 0):.3f}")
    print(f"  • Lexical aggregate: {stats.get('lexical_aggregate_mean', 0):.3f}")
    print(f"  • Semantic aggregate: {stats.get('semantic_aggregate_mean', 0):.3f}")
    print(f"  • Context aggregate: {stats.get('context_aggregate_mean', 0):.3f}")

    # Top metrics
    print(f"\n🏆 CÁC CHỈ SỐ HÀNG ĐẦU:")
    top_metrics = [
        ('ROUGE-L F1', 'rougeL_f1_mean'),
        ('SBERT Similarity', 'sbert_similarity_mean'),
        ('Context Coverage', 'context_coverage_mean')
    ]

    for name, key in top_metrics:
        if key in stats:
            print(f"  • {name}: {stats[key]:.3f}")

    # Phân tích theo độ khó (nếu có)
    detailed = results.get("detailed_results", [])
    if detailed and "difficulty" in detailed[0]:
        difficulties = {}
        for result in detailed:
            diff = result.get("difficulty", "Unknown")
            if diff not in difficulties:
                difficulties[diff] = []
            difficulties[diff].append(result.get("overall_score", 0))

        print(f"\n🎯 PHÂN TÍCH THEO ĐỘ KHÓ:")
        for diff, scores in difficulties.items():
            if scores:
                avg = np.mean(scores)
                print(f"  • {diff}: {avg:.3f} ({len(scores)} mẫu)")


# ========== HÀM CHÍNH ==========
def main():
    """Hàm main để chạy đánh giá"""
    print("=" * 80)
    print("🤖 HỆ THỐNG ĐÁNH GIÁ TÓM TẮT CHAT TIẾNG VIỆT")
    print("=" * 80)

    # Cấu hình hệ thống
    config = SystemConfig(
        ollama_enabled=False,  # Tắt Ollama để chạy nhanh
        use_llm_judge=False,
        cache_enabled=True,
        use_context=True
    )

    # Khởi tạo evaluator
    evaluator = VietnameseSummaryEvaluator(config)

    # Dữ liệu mẫu từ câu hỏi của bạn
    sample_data = [
        {
            "id": 1,
            "topic": "Lên lịch đi nhậu & Chốt địa điểm",
            "dialogue": """Nam: Hế lô ae, hnay có kèo j k? Đang vã quá 🍺
Tùng: T đang ở cty, chắc tầm 7h mới lượn đc.
Nam: Thế 7h30 nhậu nhá. Quán cũ chỗ đường láng ấy.
Lan: Quán đó hnay đóng cửa sửa r mng ơi. T đi qua thấy treo biển.
Nam: Vãi, s đen v? Thế qua quán bia hơi gần ngã tư sở đi.
Tùng: Quán đó đông lắm, sợ k có chỗ đâu.
Lan: Hay qua lẩu nướng chỗ Nguyễn Trãi đi, t có voucher giảm 20% nè 🥩
Nam: Ok lun, deal hời vãi. Check xem còn bàn k bà.
Lan: Đang ib shop... Đợi xíu...
Lan: Họ bảo còn bàn tầng 2 nha, t book lun r.
Tùng: Chốt nhá. Mà ai qua đón t k? Xe t đang thủng lốp r 😭
Nam: T tiện đường nè, tí t qua. Tầm 7h15 có mặt ở cổng cty m nhé.
Tùng: Ok tks m nha. Cứu tinh vãi.
Lan: Mng nhớ đến đúng h, voucher chỉ áp dụng trc 8h thui đó.
Nam: Biết r khổ lắm nói mãi. Kkk.
Tùng: Gút chóp bà Lan.
Nam: Thêm thèng Hùng nữa k?
Lan: Nó bảo hnay đi kỉ niệm vs ngy r, k đi đc đâu.
Tùng: Sợ ngy vãi, thui kệ nó đi.
Nam: Ok, chốt 3 người. See ya!""",
            "summary": "Nam, Tùng và Lan lên kế hoạch đi nhậu vào lúc 19:30 tại quán lẩu nướng ở Nguyễn Trãi để dùng voucher giảm giá 20%. Nam sẽ đón Tùng tại công ty lúc 19:15. Nhóm chốt 3 người tham gia do Hùng bận việc riêng.",
            "difficulty": "Easy - Entity extraction (Time, Place, Participant)"
        }
    ]

    # Tạo generated summary để test (trong thực tế, đây là output từ hệ thống của bạn)
    generated_summaries = [
        "Nhóm bạn Nam, Tùng, Lan hẹn nhau đi nhậu lúc 7h30 tại quán lẩu nướng Nguyễn Trãi. Nam sẽ đón Tùng lúc 7h15. Chỉ có 3 người tham gia."
    ]

    # Đánh giá batch
    print("\n🚀 Đang chạy đánh giá...")
    results = evaluator.evaluate_batch(sample_data, generated_summaries)

    # In báo cáo
    print_detailed_report(results)

    # Lưu kết quả
    save_results(results, "evaluation_results.json")

    # In kết quả chi tiết cho mẫu đầu tiên
    if results.get("detailed_results"):
        sample = results["detailed_results"][0]
        print(f"\n📄 KẾT QUẢ MẪU #{sample.get('id', 1)}:")
        print(f"  • Topic: {sample.get('topic', '')}")
        print(f"  • Difficulty: {sample.get('difficulty', '')}")
        print(f"  • Overall Score: {sample.get('overall_score', 0):.3f}")
        print(f"  • ROUGE-L F1: {sample.get('rougeL_f1', 0):.3f}")
        print(f"  • SBERT Similarity: {sample.get('sbert_similarity', 0):.3f}")
        print(f"  • Compression Ratio: {sample.get('compression_ratio', 0):.2%}")

    print("\n" + "=" * 80)
    print("✅ ĐÁNH GIÁ HOÀN TẤT!")
    print("=" * 80)


# ========== HÀM CHẠY TỪ FILE JSON ==========
def evaluate_from_json(input_file: str, output_file: str = None, config: SystemConfig = None):
    """
    Đánh giá từ file JSON

    Args:
        input_file: Đường dẫn đến file JSON đầu vào
        output_file: Đường dẫn đến file kết quả (mặc định: evaluation_<input_file>.json)
        config: Cấu hình hệ thống
    """
    print(f"📁 Đang tải dữ liệu từ: {input_file}")

    # Tải dữ liệu
    data = load_json_data(input_file)
    if not data:
        print("❌ Không có dữ liệu để đánh giá")
        return

    print(f"📊 Đã tải {len(data)} mẫu")

    # Cấu hình mặc định
    if config is None:
        config = SystemConfig(
            ollama_enabled=False,
            use_llm_judge=False,
            cache_enabled=True
        )

    # Khởi tạo evaluator
    evaluator = VietnameseSummaryEvaluator(config)

    # Đánh giá (giả sử generated summaries giống reference để demo)
    results = evaluator.evaluate_batch(data)

    # Lưu kết quả
    if output_file is None:
        input_name = Path(input_file).stem
        output_file = f"evaluation_{input_name}.json"

    save_results(results, output_file)
    print_detailed_report(results)

    return results


# ========== CLI INTERFACE ==========
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Đánh giá tóm tắt chat tiếng Việt")
    parser.add_argument("--input", "-i", type=str, help="Đường dẫn đến file JSON đầu vào")
    parser.add_argument("--output", "-o", type=str, help="Đường dẫn đến file kết quả")
    parser.add_argument("--ollama", action="store_true", help="Bật chế độ Ollama LLM judge")
    parser.add_argument("--llm-judge", action="store_true", help="Bật LLM judge evaluation")

    args = parser.parse_args()

    if args.input:
        # Chạy từ file JSON
        config = SystemConfig(
            ollama_enabled=args.ollama,
            use_llm_judge=args.llm_judge
        )
        evaluate_from_json(args.input, args.output, config)
    else:
        # Chạy mẫu demo
        main()