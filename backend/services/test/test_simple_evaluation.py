#!/usr/bin/env python3
"""
简化的评估测试脚本，用于测试重排序功能
此脚本绕过了可能存在问题的依赖，专注于核心评估逻辑
"""

import asyncio
import json
import os
from datetime import datetime
import sys
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# 修复Milvus路径配置
import sys
from pathlib import Path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 修改Milvus配置以使用正确的路径
from utils import config
config.MILVUS_CONFIG["uri"] = str(Path(__file__).parent.parent.parent / "backend" / "03-vector-store" / "langchain_milvus.db")

# 修复路径问题 - 从当前文件位置正确计算路径
current_dir = Path(__file__).resolve().parent
backend_dir = current_dir.parent.parent
config.MILVUS_CONFIG["uri"] = str(backend_dir / "03-vector-store" / "langchain_milvus.db")

# 尝试导入必要的组件
try:
    from services.search_service import SearchService
    import numpy as np
    print("✅ 成功导入必要组件")
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

class SimpleEvaluationService:
    """
    简化的评估服务类，用于测试重排序效果
    """
    def __init__(self):
        """
        初始化评估服务
        """
        self.search_service = SearchService()

    def calculate_hit_rate(self, retrieved_docs: list, relevant_docs: list) -> float:
        """
        计算命中率 - 在检索结果中找到的相关文档比例
        """
        if not retrieved_docs:
            return 0.0
        
        hits = 0
        for doc in retrieved_docs:
            doc_source = doc.get("metadata", {}).get("source", "")
            doc_page = doc.get("metadata", {}).get("page", "")
            
            for relevant in relevant_docs:
                if isinstance(relevant, dict):
                    if (relevant.get("source") == doc_source or 
                        relevant.get("page") == doc_page):
                        hits += 1
                        break
                else:
                    if str(relevant) == str(doc_source) or str(relevant) == str(doc_page):
                        hits += 1
                        break
        
        return hits / len(retrieved_docs) if retrieved_docs else 0.0

    def calculate_recall_rate(self, retrieved_docs: list, relevant_docs: list) -> float:
        """
        计算召回率 - 检索到的相关文档占所有相关文档的比例
        修复：使用 set 去重，确保每个 relevant_doc 最多只能被匹配一次
        """
        if not relevant_docs:
            return 0.0
        
        # 创建已匹配的相关文档集合，防止重复计数
        matched_relevant_docs = set()
        
        for doc in retrieved_docs:
            doc_source = doc.get("metadata", {}).get("source", "")
            doc_page = doc.get("metadata", {}).get("page", "")
            
            for relevant in relevant_docs:
                if isinstance(relevant, dict):
                    if (relevant.get("source") == doc_source or 
                        relevant.get("page") == doc_page):
                        # 使用 source + page 作为唯一标识符
                        key = f"{relevant.get('source', '')}_{relevant.get('page', '')}"
                        matched_relevant_docs.add(key)
                        break
                else:
                    if str(relevant) == str(doc_source) or str(relevant) == str(doc_page):
                        key = f"{str(relevant)}"
                        matched_relevant_docs.add(key)
                        break
        
        return len(matched_relevant_docs) / len(relevant_docs)

    def calculate_ndcg_score(self, retrieved_docs: list, relevant_docs: list, k: int = 10) -> float:
        """
        计算NDCG (Normalized Discounted Cumulative Gain) 分数
        """
        if not retrieved_docs:
            return 0.0
        
        # 创建相关性评分数组
        relevance_scores = []
        for i, doc in enumerate(retrieved_docs[:k]):
            doc_source = doc.get("metadata", {}).get("source", "")
            doc_page = doc.get("metadata", {}).get("page", "")
            
            is_relevant = False
            for relevant in relevant_docs:
                if isinstance(relevant, dict):
                    if (relevant.get("source") == doc_source or 
                        relevant.get("page") == doc_page):
                        is_relevant = True
                        break
                else:
                    if str(relevant) == str(doc_source) or str(relevant) == str(doc_page):
                        is_relevant = True
                        break
            
            relevance_scores.append(1 if is_relevant else 0)
        
        if not relevance_scores:
            return 0.0
        
        # 计算DCG
        dcg = relevance_scores[0]  # 第一个元素不打折
        for i in range(1, len(relevance_scores)):
            dcg += relevance_scores[i] / np.log2(i + 1)
        
        # 计算理想DCG
        ideal_relevance = sorted(relevance_scores, reverse=True)
        idcg = ideal_relevance[0]
        for i in range(1, len(ideal_relevance)):
            idcg += ideal_relevance[i] / np.log2(i + 1)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg

    def calculate_mrr_score(self, retrieved_docs: list, relevant_docs: list) -> float:
        """
        计算MRR (Mean Reciprocal Rank) 分数
        """
        for i, doc in enumerate(retrieved_docs):
            doc_source = doc.get("metadata", {}).get("source", "")
            doc_page = doc.get("metadata", {}).get("page", "")
            
            for relevant in relevant_docs:
                if isinstance(relevant, dict):
                    if (relevant.get("source") == doc_source or 
                        relevant.get("page") == doc_page):
                        return 1.0 / (i + 1)  # 返回第一个相关文档的倒数排名
                else:
                    if str(relevant) == str(doc_source) or str(relevant) == str(doc_page):
                        return 1.0 / (i + 1)
        
        return 0.0

    def _analyze_scores(self, results: list) -> dict:
        """
        分析结果的分数分布
        """
        if not results:
            return {"max": 0.0, "min": 0.0, "avg": 0.0}
        
        scores = []
        for result in results:
            score = result.get('score', 0.0)
            # 确保 score 是数字类型
            if isinstance(score, (int, float)):
                scores.append(float(score))
            else:
                scores.append(0.0)
        
        if not scores:
            return {"max": 0.0, "min": 0.0, "avg": 0.0}
        
        return {
            "max": max(scores),
            "min": min(scores),
            "avg": sum(scores) / len(scores)
        }

    async def _analyze_thresholds(self, query: str, collection_id: str, top_k: int = 10) -> dict:
        """
        分析不同阈值下的结果数量
        """
        threshold_list = [0.0, 0.3, 0.5, 0.7]
        threshold_analysis = {}
        
        print("📊 Threshold 分析：")
        for threshold in threshold_list:
            try:
                results = await self.search_service.search(
                    query=query,
                    collection_id=collection_id,
                    top_k=top_k,
                    threshold=threshold,
                    use_rerank=False
                )
                result_count = len(results.get("results", []))
                threshold_analysis[threshold] = result_count
                print(f"   threshold={threshold} → {result_count} results")
            except Exception as e:
                print(f"   threshold={threshold} → Error: {e}")
                threshold_analysis[threshold] = 0
        
        return threshold_analysis

    async def compare_search_quality(self, 
                                   query: str, 
                                   collection_id: str, 
                                   top_k: int = 10, 
                                   threshold: float = 0.7,
                                   relevant_docs: list = None) -> dict:
        """
        对比启用和未启用重排序的搜索质量
        """
        if relevant_docs is None:
            relevant_docs = []
        
        print(f"🔍 开始对比搜索质量 - 查询: {query}")
        print(f"📦 集合ID: {collection_id}")
        
        # 执行阈值分析
        await self._analyze_thresholds(query, collection_id, top_k)
        
        try:
            # 执行不带重排序的搜索
            print("⏳ 执行不带重排序的搜索...")
            print(f"📊 使用阈值: {threshold} (第一次搜索)")
            
            # 尝试第一次搜索，使用原始阈值
            results_without_rerank = await self.search_service.search(
                query=query,
                collection_id=collection_id,
                top_k=top_k,
                threshold=threshold,
                use_rerank=False
            )
            
            # 检查结果并打印数量
            results_without_rerank_list = results_without_rerank.get("results", [])
            print(f"📊 无重排序结果数量: {len(results_without_rerank_list)}")
            
            # 如果结果为空，尝试第二次搜索，阈值设为0.0
            if len(results_without_rerank_list) == 0:
                print("⚠️ 无重排序搜索结果为空，尝试阈值=0.0...")
                results_without_rerank = await self.search_service.search(
                    query=query,
                    collection_id=collection_id,
                    top_k=top_k,
                    threshold=0.0,
                    use_rerank=False
                )
                results_without_rerank_list = results_without_rerank.get("results", [])
                print(f"📊 无重排序结果数量 (阈值=0.0): {len(results_without_rerank_list)}")
                
                # 如果仍然为空，打印警告
                if len(results_without_rerank_list) == 0:
                    print("⚠️ No results retrieved. Possible reasons: high threshold, empty collection, embedding mismatch")
                    
                    # 额外调试信息
                    print(f"🔧 当前使用的embedding模型: {getattr(self.search_service.embedding_service, 'model_name', 'Unknown') if hasattr(self.search_service, 'embedding_service') else 'Not set'}")
                    print(f"🔧 当前Milvus路径: {config.MILVUS_CONFIG['uri']}")
            
            # 打印前10个结果的分数
            if results_without_rerank_list:
                print(f"📈 无重排序 - 前{min(10, len(results_without_rerank_list))}个结果的分数:")
                for i, result in enumerate(results_without_rerank_list[:10]):
                    score = result.get('score', 'N/A')
                    source = result.get('metadata', {}).get('source', 'N/A')
                    page = result.get('metadata', {}).get('page', 'N/A')
                    # 安全打印 score
                    if isinstance(score, (int, float)):
                        print(f"   {i+1}. 分数: {score:.4f}, 来源: {source}, 页码: {page}")
                    else:
                        print(f"   {i+1}. 分数: {score}, 来源: {source}, 页码: {page}")
            
            # 分析无重排序结果的分数分布
            score_stats_without = self._analyze_scores(results_without_rerank_list)
            print(f"📊 无重排序 Score 分布：")
            print(f"   max: {score_stats_without['max']:.4f}")
            print(f"   min: {score_stats_without['min']:.4f}")
            print(f"   avg: {score_stats_without['avg']:.4f}")
            
            # 执行带重排序的搜索
            print("\n⏳ 执行带重排序的搜索...")
            print(f"📊 使用阈值: {threshold} (第一次搜索)")
            
            results_with_rerank = await self.search_service.search(
                query=query,
                collection_id=collection_id,
                top_k=top_k,
                threshold=threshold,
                use_rerank=True
            )
            
            # 检查结果并打印数量
            results_with_rerank_list = results_with_rerank.get("results", [])
            print(f"📊 有重排序结果数量: {len(results_with_rerank_list)}")
            
            # 如果结果为空，尝试第二次搜索，阈值设为0.0
            if len(results_with_rerank_list) == 0:
                print("⚠️ 有重排序搜索结果为空，尝试阈值=0.0...")
                results_with_rerank = await self.search_service.search(
                    query=query,
                    collection_id=collection_id,
                    top_k=top_k,
                    threshold=0.0,
                    use_rerank=True
                )
                results_with_rerank_list = results_with_rerank.get("results", [])
                print(f"📊 有重排序结果数量 (阈值=0.0): {len(results_with_rerank_list)}")
                
                # 如果仍然为空，打印警告
                if len(results_with_rerank_list) == 0:
                    print("⚠️ No results retrieved. Possible reasons: high threshold, empty collection, embedding mismatch")
                    
                    # 额外调试信息
                    print(f"🔧 当前使用的embedding模型: {getattr(self.search_service.embedding_service, 'model_name', 'Unknown') if hasattr(self.search_service, 'embedding_service') else 'Not set'}")
                    print(f"🔧 当前Milvus路径: {config.MILVUS_CONFIG['uri']}")
            
            # 打印前10个结果的分数
            if results_with_rerank_list:
                print(f"📈 有重排序 - 前{min(10, len(results_with_rerank_list))}个结果的分数:")
                for i, result in enumerate(results_with_rerank_list[:10]):
                    score = result.get('score', 'N/A')
                    source = result.get('metadata', {}).get('source', 'N/A')
                    page = result.get('metadata', {}).get('page', 'N/A')
                    # 安全打印 score
                    if isinstance(score, (int, float)):
                        print(f"   {i+1}. 分数: {score:.4f}, 来源: {source}, 页码: {page}")
                    else:
                        print(f"   {i+1}. 分数: {score}, 来源: {source}, 页码: {page}")
            
            # 分析有重排序结果的分数分布
            score_stats_with = self._analyze_scores(results_with_rerank_list)
            print(f"📊 有重排序 Score 分布：")
            print(f"   max: {score_stats_with['max']:.4f}")
            print(f"   min: {score_stats_with['min']:.4f}")
            print(f"   avg: {score_stats_with['avg']:.4f}")
            
            # 比较两次搜索的结果数量
            print(f"\n🔍 结果数量对比:")
            print(f"   无重排序 (阈值={threshold}): {len(results_without_rerank.get('results', []))}")
            print(f"   有重排序 (阈值={threshold}): {len(results_with_rerank.get('results', []))}")
            
            # 计算评估指标
            without_rerank_metrics = self._calculate_metrics(
                results_without_rerank.get("results", []), 
                relevant_docs
            )
            with_rerank_metrics = self._calculate_metrics(
                results_with_rerank.get("results", []), 
                relevant_docs
            )
            
            comparison_result = {
                "query": query,
                "collection_id": collection_id,
                "parameters": {
                    "top_k": top_k,
                    "threshold": threshold
                },
                "results_without_rerank": {
                    "metrics": without_rerank_metrics,
                    "top_results": results_without_rerank.get("results", [])[:3],  # 只显示前3个结果
                    "score_stats": score_stats_without
                },
                "results_with_rerank": {
                    "metrics": with_rerank_metrics,
                    "top_results": results_with_rerank.get("results", [])[:3],  # 只显示前3个结果
                    "score_stats": score_stats_with
                },
                "improvement": {
                    "hit_rate_improvement": with_rerank_metrics["hit_rate"] - without_rerank_metrics["hit_rate"],
                    "recall_rate_improvement": with_rerank_metrics["recall_rate"] - without_rerank_metrics["recall_rate"],
                    "ndcg_improvement": with_rerank_metrics["ndcg_score"] - without_rerank_metrics["ndcg_score"],
                    "mrr_improvement": with_rerank_metrics["mrr_score"] - without_rerank_metrics["mrr_score"]
                }
            }
            
            return comparison_result
            
        except Exception as e:
            print(f"❌ 搜索过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _calculate_metrics(self, results: list, relevant_docs: list) -> dict:
        """
        计算评估指标
        """
        hit_rate = self.calculate_hit_rate(results, relevant_docs)
        recall_rate = self.calculate_recall_rate(results, relevant_docs)
        ndcg_score = self.calculate_ndcg_score(results, relevant_docs)
        mrr_score = self.calculate_mrr_score(results, relevant_docs)
        
        return {
            "hit_rate": hit_rate,
            "recall_rate": recall_rate,
            "ndcg_score": ndcg_score,
            "mrr_score": mrr_score,
            "total_results": len(results)
        }

async def main():
    print("🎯 RAG系统重排序评估测试")
    print("="*60)
    
    # 使用用户提供的参数
    query = "was ist minimaler Reifendruck?"
    collection_id = "_2026_id_4_german_ollama_20260313215205"
    
    # 定义相关文档（基于用户提供的搜索结果分析）
    relevant_docs = [
        {"source": "2026-id-4-german.pdf", "page": 649},
        {"source": "2026-id-4-german.pdf", "page": 648},
        {"source": "2026-id-4-german.pdf", "page": 652}
    ]
    
    try:
        # 创建评估服务实例
        evaluator = SimpleEvaluationService()
        
        # 运行对比评估
        result = await evaluator.compare_search_quality(
            query=query,
            collection_id=collection_id,
            top_k=10,
            threshold=0.7,
            relevant_docs=relevant_docs
        )
        
        # 输出结果
        print(f"\n📊 评估结果:")
        print(f"   集合: {result['collection_id']}")
        print(f"   参数: top_k={result['parameters']['top_k']}, threshold={result['parameters']['threshold']}")
        
        print(f"\n📈 无重排序结果:")
        without = result['results_without_rerank']['metrics']
        print(f"   • 命中率 (Hit Rate): {without['hit_rate']:.3f}")
        print(f"   • 召回率 (Recall Rate): {without['recall_rate']:.3f}")
        print(f"   • NDCG分数: {without['ndcg_score']:.3f}")
        print(f"   • MRR分数: {without['mrr_score']:.3f}")
        
        print(f"\n📈 有重排序结果:")
        with_rerank = result['results_with_rerank']['metrics']
        print(f"   • 命中率 (Hit Rate): {with_rerank['hit_rate']:.3f}")
        print(f"   • 召回率 (Recall Rate): {with_rerank['recall_rate']:.3f}")
        print(f"   • NDCG分数: {with_rerank['ndcg_score']:.3f}")
        print(f"   • MRR分数: {with_rerank['mrr_score']:.3f}")
        
        print(f"\n✨ 改进效果:")
        improvement = result['improvement']
        print(f"   • 命中率提升: {improvement['hit_rate_improvement']:+.3f}")
        print(f"   • 召回率提升: {improvement['recall_rate_improvement']:+.3f}")
        print(f"   • NDCG提升: {improvement['ndcg_improvement']:+.3f}")
        print(f"   • MRR提升: {improvement['mrr_improvement']:+.3f}")
        
        # 显示前几个结果的对比
        print(f"\n📋 前3个结果对比:")
        print("   无重排序:")
        for i, res in enumerate(result['results_without_rerank']['top_results']):
            page = res['metadata'].get('page', 'N/A')
            score = res.get('score', 0)
            source = res['metadata'].get('source', 'N/A')
            print(f"     {i+1}. 来源: {source}, 页码: {page}, 相似度: {score:.3f}")
        
        print("   有重排序:")
        for i, res in enumerate(result['results_with_rerank']['top_results']):
            page = res['metadata'].get('page', 'N/A')
            score = res.get('score', 0)
            source = res['metadata'].get('source', 'N/A')
            print(f"     {i+1}. 来源: {source}, 页码: {page}, 相似度: {score:.3f}")
        
        print(f"\n✅ 评估完成!")
        
        # 在最后显示特定问题的结果
        print(f"\n❓ 特定问题查询结果: was ist minimaler Reifendruck?")
        print("   根据搜索结果，相关信息可能出现在以下文档中：")
        # 显示与该查询最相关的前几个结果
        top_results = result['results_with_rerank']['top_results']
        for i, res in enumerate(top_results[:5]):  # 显示前5个结果
            page = res['metadata'].get('page', 'N/A')
            score = res.get('score', 0)
            source = res['metadata'].get('source', 'N/A')
            content_preview = res.get('text', '')[:200] if res.get('text') else 'No content preview'
            print(f"     {i+1}. 来源: {source}, 页码: {page}, 相似度: {score:.3f}")
            print(f"        内容预览: {content_preview}...")
        
    except Exception as e:
        print(f"❌ 评估过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)