"""
RAG系统评估脚本

评估维度：
1. 检索质量 - Recall@K, MRR, Hit Rate
2. 答案质量 - LLM-as-Judge（相关性、准确性、完整性）
3. 系统性能 - 响应时间、首token延迟、成功率

用法:
    python -m evaluation.run_eval
    python -m evaluation.run_eval --queries 20  # 只跑前20条
    python -m evaluation.run_eval --skip-retrieval  # 跳过检索评估
"""
import argparse
import io
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Any, Optional

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from base import logger


def load_dataset(path: str = None) -> List[Dict]:
    if path is None:
        path = os.path.join(
            os.path.dirname(__file__), "eval_dataset.json"
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class EvaluationRunner:
    def __init__(self):
        self.results: List[Dict] = []
        self.unified_service = None
        self.rag_system = None
        self.vector_store = None
        self.mysql_system = None

    def _init_services(self):
        from services.unified_qa_service import UnifiedQAService
        self.unified_service = UnifiedQAService()
        logger.info("统一问答服务初始化完成")

    def _init_rag_only(self):
        """仅初始化RAG组件，用于检索质量评估。"""
        from rag_qa.core.rag_system import RAGSystem
        from rag_qa.core.vector_store import VectorStore
        from services.llm_service import LLMService
        llm = LLMService()
        self.vector_store = VectorStore()
        self.rag_system = RAGSystem(vector_store=self.vector_store, llm=llm)
        logger.info("RAG系统初始化完成（检索评估模式）")

    # ---------- 1. 检索质量评估 ----------

    def evaluate_retrieval(self, item: Dict) -> Dict[str, Any]:
        """
        评估单个查询的检索质量。
        返回：retrieved_docs, recall@k, mrr, hit_rate
        """
        query = item["query"]
        expected_source = item.get("expected_source")

        if not expected_source or item["query_type"] in ("general", "mysql"):
            return {
                "query": query,
                "skipped": True,
                "reason": "非RAG查询",
            }

        try:
            docs = self.rag_system.retrieve_and_merge(
                query, source_filter=[expected_source]
            )
            retrieved_texts = [doc.page_content for doc in docs]

            result = {
                "query": query,
                "expected_source": expected_source,
                "retrieved_count": len(docs),
                "retrieved_texts": [t[:100] + "..." for t in retrieved_texts],
            }

            if not retrieved_texts:
                result["hit_rate"] = 0.0
                result["recall_at_3"] = 0.0
                result["mrr"] = 0.0
                return result

            expected_answer = item.get("expected_answer", "")
            hit_positions = []
            for i, text in enumerate(retrieved_texts):
                if expected_answer and expected_answer.lower() in text.lower():
                    hit_positions.append(i)

            if hit_positions:
                result["hit_rate"] = 1.0
                result["mrr"] = 1.0 / (hit_positions[0] + 1)
                result["recall_at_3"] = sum(1 for p in hit_positions if p < 3) / min(3, len(retrieved_texts))
            else:
                result["hit_rate"] = 0.0
                result["mrr"] = 0.0
                result["recall_at_3"] = 0.0

            return result
        except Exception as e:
            logger.error(f"检索评估失败 [{query}]: {e}")
            return {"query": query, "error": str(e), "hit_rate": 0.0, "mrr": 0.0}

    # ---------- 2. 答案质量评估（LLM-as-Judge） ----------

    def evaluate_answer_quality(self, item: Dict, actual_answer: str) -> Dict[str, Any]:
        """
        使用LLM作为评判者评估答案质量。
        评分维度：相关性(1-5)、准确性(1-5)、完整性(1-5)
        """
        if not actual_answer or actual_answer.startswith("抱歉") or actual_answer == "SQL未找到答案":
            return {
                "query": item["query"],
                "relevance": 0,
                "accuracy": 0,
                "completeness": 0,
                "score": 0,
                "judge_reason": "无有效答案",
            }

        query = item["query"]
        expected = item.get("expected_answer", "")
        category = item.get("category", "")

        judge_prompt = f"""你是一个专业的AI助手质量评审员。请对以下问答进行评分。

## 用户问题
{query}

## 问题类型
{category}

## 参考答案（期望答案）
{expected if expected else '（通用知识/开放性问题，无标准参考）'}

## 系统实际回答
{actual_answer[:1000]}

## 评分标准（每项1-5分）：
- **相关性**：回答是否与问题相关（1完全不相关，5高度相关）
- **准确性**：回答内容是否正确无误（1完全错误，5完全准确）
- **完整性**：回答是否充分完整地回答了问题（1严重遗漏，5非常完整）

请严格按照以下JSON格式输出，不要输出其他内容：
{{"relevance": <1-5>, "accuracy": <1-5>, "completeness": <1-5>, "reason": "<简短评价>"}}
"""

        try:
            from services.llm_service import LLMService
            llm = LLMService()
            raw_output = llm(judge_prompt)
            score_text = raw_output.strip()

            start = score_text.find("{")
            end = score_text.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = score_text[start:end]
                scores = json.loads(json_str)
                scores["score"] = (
                    scores.get("relevance", 0)
                    + scores.get("accuracy", 0)
                    + scores.get("completeness", 0)
                ) / 3.0
                scores["query"] = query
                return scores
        except Exception as e:
            logger.error(f"LLM Judge 评估失败 [{query}]: {e}")

        return {
            "query": query,
            "relevance": -1,
            "accuracy": -1,
            "completeness": -1,
            "score": -1,
            "judge_reason": f"评估异常",
        }

    # ---------- 3. 性能评估 ----------

    def evaluate_performance(self, item: Dict) -> Dict[str, Any]:
        """测量单次查询的性能指标。"""
        query = item["query"]
        source = item.get("expected_source")
        qtype = item.get("query_type", "auto")

        result = {"query": query, "query_type": qtype}
        try:
            start_total = time.time()
            answer_parts = []

            first_token_time = None
            token_count = 0

            for event in self.unified_service.query_stream(
                query=query,
                source_filter=[source] if source else None,
                system="auto",
            ):
                et = event.get("type")
                if et == "token":
                    if first_token_time is None:
                        first_token_time = time.time()
                    answer_parts.append(event.get("text", ""))
                    token_count += 1
                elif et == "done":
                    result["processing_time"] = round(event.get("processing_time", 0), 2)
                    result["system_used"] = event.get("system_used", "unknown")
                    result["full_answer"] = event.get("full_answer", "")
                elif et == "error":
                    result["error"] = event.get("message", "未知错误")
                    break

            total_time = time.time() - start_total
            result["total_time"] = round(total_time, 2)

            if first_token_time:
                result["ttft"] = round(first_token_time - start_total, 2)
            else:
                result["ttft"] = None

            result["token_count"] = token_count
            result["answer_length"] = len("".join(answer_parts))
            result["success"] = bool(result.get("full_answer"))

        except Exception as e:
            result["success"] = False
            result["error"] = str(e)
            result["total_time"] = round(time.time() - start_total, 2) if 'start_total' in dir() else -1

        return result

    # ---------- 主流程 ----------

    def run_all(self, dataset: List[Dict], skip_retrieval=False, skip_judge=False):
        results = {
            "timestamp": datetime.now().isoformat(),
            "dataset_size": len(dataset),
            "performance_results": [],
            "retrieval_results": [],
            "quality_results": [],
            "summary": {},
        }

        print("\n" + "=" * 60)
        print("📊 EduRAG 系统评估开始")
        print("=" * 60)
        print(f"数据集大小: {len(dataset)} 条")
        print(f"跳过检索评估: {skip_retrieval}")
        print(f"跳过答案质量评估: {skip_judge}")
        print("-" * 60)

        # 初始化服务
        self._init_services()
        if not skip_retrieval:
            self._init_rag_only()

        for i, item in enumerate(dataset):
            qid = item["id"]
            query = item["query"]
            qtype = item.get("query_type", "?")
            print(f"\n[{i+1}/{len(dataset)}] Q{qid} ({qtype}): {query[:50]}...")

            perf = self.evaluate_performance(item)
            results["performance_results"].append(perf)
            status = "✅" if perf.get("success") else "❌"
            sys_used = perf.get("system_used", "-")
            ttft = perf.get("ttft")
            pt = perf.get("processing_time", -1)
            print(f"   {status} 系统={sys_used} 耗时={pt}s 首Token={ttft}s")

            if not skip_retrieval and qtype == "rag":
                ret = self.evaluate_retrieval(item)
                results["retrieval_results"].append(ret)
                hr = ret.get("hit_rate", 0)
                mrr = ret.get("mrr", 0)
                r3 = ret.get("recall_at_3", 0)
                print(f"   📡 检索: Hit={hr:.1%} MRR={mrr:.3f} Recall@3={r3:.1%}")

            if not skip_judge and perf.get("full_answer"):
                qual = self.evaluate_answer_quality(item, perf["full_answer"])
                results["quality_results"].append(qual)
                sc = qual.get("score", -1)
                rel = qual.get("relevance", -1)
                acc = qual.get("accuracy", -1)
                reason = qual.get("judge_reason", "")[:50]
                print(f"   ⭐ 质量: 总分={sc:.1f} 相关性={rel} 准确性={acc} | {reason}")

        # 汇总统计
        results["summary"] = self._compute_summary(results)

        return results

    @staticmethod
    def _compute_summary(results: Dict) -> Dict:
        summary = {}

        # 性能汇总
        perfs = results["performance_results"]
        successes = [p for p in perfs if p.get("success")]
        summary["total_queries"] = len(perfs)
        summary["success_count"] = len(successes)
        summary["success_rate"] = round(len(successes) / max(len(perfs), 1), 4)

        times = [p.get("processing_time", 0) for p in successes]
        if times:
            summary["avg_processing_time"] = round(sum(times) / len(times), 2)
            summary["min_processing_time"] = round(min(times), 2)
            summary["max_processing_time"] = round(max(times), 2)
            summary["median_processing_time"] = round(sorted(times)[len(times)//2], 2)

        ttfts = [p.get("ttft") for p in successes if p.get("ttft")]
        if ttfts:
            summary["avg_ttft"] = round(sum(ttfts) / len(ttfts), 2)

        # MySQL命中率
        mysql_hits = [p for p in successes if p.get("system_used") == "mysql"]
        rag_hits = [p for p in successes if p.get("system_used") == "rag"]
        summary["mysql_hit_count"] = len(mysql_hits)
        summary["rag_hit_count"] = len(rag_hits)

        # 检索汇总
        rets = results.get("retrieval_results", [])
        valid_rets = [r for r in rets if not r.get("skipped") and "hit_rate" in r]
        if valid_rets:
            summary["avg_hit_rate"] = round(sum(r["hit_rate"] for r in valid_rets) / len(valid_rets), 4)
            summary["avg_mrr"] = round(sum(r["mrr"] for r in valid_rets) / len(valid_rets), 4)
            avg_r3 = sum(r.get("recall_at_3", 0) for r in valid_rets) / len(valid_rets)
            summary["avg_recall_at_3"] = round(avg_r3, 4)

        # 质量汇总
        quals = results.get("quality_results", [])
        valid_quals = [q for q in quals if q.get("score", -1) >= 0]
        if valid_quals:
            summary["avg_quality_score"] = round(sum(q["score"] for q in valid_quals) / len(valid_quals), 2)
            summary["avg_relevance"] = round(sum(q["relevance"] for q in valid_quals) / len(valid_quals), 2)
            summary["avg_accuracy"] = round(sum(q["accuracy"] for q in valid_quals) / len(valid_quals), 2)
            summary["avg_completeness"] = round(sum(q["completeness"] for q in valid_quals) / len(valid_quals), 2)

        return summary

    def generate_report(self, results: Dict, output_path: str = None):
        """生成Markdown格式的评估报告。"""
        s = results["summary"]

        lines = [
            "# EduRAG 系统评估报告",
            "",
            f"> 生成时间: {results['timestamp']}",
            f"> 数据集规模: {results['dataset_size']} 条",
            "",
            "---",
            "",
            "## 一、整体性能概览",
            "",
            "| 指标 | 数值 | 说明 |",
            "|------|------|------|",
            f"| 总查询数 | {s['total_queries']} | 评估数据集总条数 |",
            f"| 成功数 | {s['success_count']} | 成功返回答案的查询数 |",
            f"| **成功率** | **{s['success_rate']:.1%}** | 成功数/总数 |",
            f"| 平均响应时间 | {s.get('avg_processing_time', '-')}s | 从请求到答案完成的耗时 |",
            f"| 最快响应 | {s.get('min_processing_time', '-')}s | 最短处理时间 |",
            f"| 最慢响应 | {s.get('max_processing_time', '-')}s | 最长处理时间 |",
            f"| 中位响应时间 | {s.get('median_processing_time', '-')}s | 排序后中间值 |",
            f"| 平均首Token延迟 | {s.get('avg_ttft', '-')}s | 用户看到第一个字的时间 |",
            "",
            "## 二、路由效果分析",
            "",
            f"| 路由目标 | 数量 | 占比 |",
            f"|----------|------|------|",
            f"| MySQL命中 | {s['mysql_hit_count']} | {s['mysql_hit_count']/max(s['success_count'],1):.1%} |",
            f"| RAG系统 | {s['rag_hit_count']} | {s['rag_hit_count']/max(s['success_count'],1):.1%} |",
            "",
            "## 三、检索质量（RAG查询）",
            "",
            f"| 指标 | 数值 | 说明 |",
            f"|------|------|------|",
            f"| **Hit Rate** | **{s.get('avg_hit_rate', '-') if isinstance(s.get('avg_hit_rate'), (int,float)) else '-'}** | 至少一个相关文档被召回的比例 |",
            f"| **MRR** | **{s.get('avg_mrr', '-') if isinstance(s.get('avg_mrr'), (int,float)) else '-'}** | 平均倒数排名，越高越好 |",
            f"| **Recall@3** | **{s.get('avg_recall_at_3', '-') if isinstance(s.get('avg_recall_at_3'), (int,float)) else '-'}** | Top3中的召回率 |",
            "",
            "## 四、答案质量（LLM-as-Judge）",
            "",
            f"| 维度 | 平均分 | 满分 | 说明 |",
            f"|------|--------|------|------|",
            f"| **综合得分** | **{s.get('avg_quality_score', '-') if isinstance(s.get('avg_quality_score'), (int,float)) else '-'}** / 5.0 | 5 | 三维平均 |",
            f"| 相关性 | {s.get('avg_relevance', '-') if isinstance(s.get('avg_relevance'), (int,float)) else '-'} / 5 | 5 | 回答与问题的关联度 |",
            f"| 准确性 | {s.get('avg_accuracy', '-') if isinstance(s.get('avg_accuracy'), (int,float)) else '-'} / 5 | 5 | 回答内容的正确性 |",
            f"| 完整性 | {s.get('avg_completeness', '-') if isinstance(s.get('avg_completeness'), (int,float)) else '-'} / 5 | 5 | 回答的全面程度 |",
            "",
            "---",
            "",
            "*本报告由EduRAG自动评估脚本生成*",
        ]

        report = "\n".join(lines)

        if output_path is None:
            output_dir = os.path.join(os.path.dirname(__file__), "reports")
            os.makedirs(output_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(output_dir, f"eval_report_{ts}.md")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)

        print(f"\n📄 报告已保存: {output_path}")
        return output_path


def main():
    parser = argparse.ArgumentParser(description="EduRAG 系统评估工具")
    parser.add_argument("--queries", type=int, default=None, help="只运行前N条查询")
    parser.add_argument("--skip-retrieval", action="store_true", help="跳过检索质量评估")
    parser.add_argument("--skip-judge", action="store_true", help="跳过LLM答案质量评估")
    parser.add_argument("--output", type=str, default=None, help="报告输出路径")
    args = parser.parse_args()

    dataset = load_dataset()
    if args.queries:
        dataset = dataset[:args.queries]

    runner = EvaluationRunner()
    results = runner.run_all(
        dataset,
        skip_retrieval=args.skip_retrieval,
        skip_judge=args.skip_judge,
    )

    runner.generate_report(results, args.output)

    s = results["summary"]
    print("\n" + "=" * 60)
    print("评估结果摘要")
    print("=" * 60)
    print(f"  成功率:     {s.get('success_rate', 0):.1%}")
    print(f"  平均耗时:   {s.get('avg_processing_time', '-')}s")
    print(f"  首Token:    {s.get('avg_ttft', '-')}s")
    print(f"  MySQL命中:  {s.get('mysql_hit_count', 0)}次")
    print(f"  RAG调用:    {s.get('rag_hit_count', 0)}次")
    hr = s.get('avg_hit_rate')
    mrr = s.get('avg_mrr')
    qs = s.get('avg_quality_score')
    print(f"  Hit Rate:   {hr if isinstance(hr, (int,float)) else '-'}")
    print(f"  MRR:        {mrr if isinstance(mrr, (int,float)) else '-'}")
    print(f"  质量分:     {qs if isinstance(qs, (int,float)) else '-'}/5")
    print("=" * 60)


if __name__ == "__main__":
    main()
