"""
评估服务模块，用于评测重排序(reranking)对检索质量的影响
提供对比测试功能，比较启用和未启用重排序的搜索结果质量
"""
import logging
import json
import os
from datetime import datetime
from typing import List, Dict, Any, Tuple
from services.search_service import SearchService
import numpy as np

logger = logging.getLogger(__name__)

class EvaluationService:
    """
    评估服务类，负责评测重排序对检索质量的影响
    """
    def __init__(self):
        """
        初始化评估服务
        创建搜索服务实例，设置评估结果保存目录
        """
        self.search_service = SearchService()
        self.evaluation_results_dir = "06-evaluation-results"
        os.makedirs(self.evaluation_results_dir, exist_ok=True)

    def calculate_hit_rate(self, retrieved_docs: List[Dict], relevant_docs: List[Any]) -> float:
        """
        计算命中率 - 在检索结果中找到的相关文档比例
        
        Args:
            retrieved_docs: 检索到的文档列表
            relevant_docs: 相关文档标识列表
            
        Returns:
            float: 命中率 (0-1之间)
        """
        if not retrieved_docs:
            return 0.0
        
        hits = sum(1 for doc in retrieved_docs if self._is_relevant(doc, relevant_docs))
        return hits / len(retrieved_docs)

    def calculate_recall_rate(self, retrieved_docs: List[Dict], relevant_docs: List[Any]) -> float:
        """
        计算召回率 - 检索到的相关文档占所有相关文档的比例
        
        Args:
            retrieved_docs: 检索到的文档列表
            relevant_docs: 相关文档标识列表
            
        Returns:
            float: 召回率 (0-1之间)
        """
        if not relevant_docs:
            return 0.0
        
        found_relevant = sum(1 for doc in retrieved_docs if self._is_relevant(doc, relevant_docs))
        return found_relevant / len(relevant_docs)

    def calculate_ndcg_score(self, retrieved_docs: List[Dict], relevant_docs: List[Any], k: int = 10) -> float:
        """
        计算NDCG (Normalized Discounted Cumulative Gain) 分数
        
        Args:
            retrieved_docs: 检索到的文档列表
            relevant_docs: 相关文档标识列表
            k: 考虑的排名位置上限
            
        Returns:
            float: NDCG分数 (0-1之间)
        """
        if not retrieved_docs:
            return 0.0
        
        # 创建相关性评分数组
        relevance_scores = []
        for i, doc in enumerate(retrieved_docs[:k]):
            if self._is_relevant(doc, relevant_docs):
                relevance_scores.append(1)
            else:
                relevance_scores.append(0)
        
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

    def calculate_mrr_score(self, retrieved_docs: List[Dict], relevant_docs: List[Any]) -> float:
        """
        计算MRR (Mean Reciprocal Rank) 分数
        
        Args:
            retrieved_docs: 检索到的文档列表
            relevant_docs: 相关文档标识列表
            
        Returns:
            float: MRR分数 (0-1之间)
        """
        for i, doc in enumerate(retrieved_docs):
            if self._is_relevant(doc, relevant_docs):
                return 1.0 / (i + 1)  # 返回第一个相关文档的倒数排名
        
        return 0.0

    def _is_relevant(self, doc: Dict, relevant_docs: List[Any]) -> bool:
        """
        判断文档是否相关
        
        Args:
            doc: 文档字典
            relevant_docs: 相关文档标识列表
            
        Returns:
            bool: 文档是否相关
        """
        # 检查文档的源文件或页码是否在相关文档列表中
        doc_source = doc.get("metadata", {}).get("source", "")
        doc_page = doc.get("metadata", {}).get("page", "")
        
        for relevant in relevant_docs:
            if isinstance(relevant, dict):
                # 如果相关文档是字典格式，检查source和page
                if (relevant.get("source") == doc_source or 
                    relevant.get("page") == doc_page):
                    return True
            else:
                # 如果相关文档是简单格式，直接比较
                if str(relevant) == str(doc_source) or str(relevant) == str(doc_page):
                    return True
        
        return False

    async def compare_search_quality(self, 
                                   query: str, 
                                   collection_id: str, 
                                   top_k: int = 10, 
                                   threshold: float = 0.7,
                                   relevant_docs: List[Any] = None) -> Dict[str, Any]:
        """
        对比启用和未启用重排序的搜索质量
        
        Args:
            query: 搜索查询文本
            collection_id: 集合ID
            top_k: 返回的最大结果数量
            threshold: 相似度阈值
            relevant_docs: 相关文档标识列表，用于评估
            
        Returns:
            Dict[str, Any]: 包含两种搜索方式结果的对比评估
        """
        if relevant_docs is None:
            relevant_docs = []
        
        logger.info(f"开始对比搜索质量 - 查询: {query}, 集合: {collection_id}")
        
        # 执行不带重排序的搜索
        logger.info("执行不带重排序的搜索...")
        results_without_rerank = await self.search_service.search(
            query=query,
            collection_id=collection_id,
            top_k=top_k,
            threshold=threshold,
            use_rerank=False
        )
        
        # 执行带重排序的搜索
        logger.info("执行带重排序的搜索...")
        results_with_rerank = await self.search_service.search(
            query=query,
            collection_id=collection_id,
            top_k=top_k,
            threshold=threshold,
            use_rerank=True
        )
        
        # 计算评估指标
        without_rerank_metrics = self._calculate_metrics(
            results_without_rerank["results"], 
            relevant_docs
        )
        with_rerank_metrics = self._calculate_metrics(
            results_with_rerank["results"], 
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
                "top_results": results_without_rerank["results"][:5]  # 只显示前5个结果
            },
            "results_with_rerank": {
                "metrics": with_rerank_metrics,
                "top_results": results_with_rerank["results"][:5]  # 只显示前5个结果
            },
            "improvement": {
                "hit_rate_improvement": with_rerank_metrics["hit_rate"] - without_rerank_metrics["hit_rate"],
                "recall_rate_improvement": with_rerank_metrics["recall_rate"] - without_rerank_metrics["recall_rate"],
                "ndcg_improvement": with_rerank_metrics["ndcg_score"] - without_rerank_metrics["ndcg_score"],
                "mrr_improvement": with_rerank_metrics["mrr_score"] - without_rerank_metrics["mrr_score"]
            }
        }
        
        logger.info(f"对比完成 - 无重排序命中率: {without_rerank_metrics['hit_rate']:.3f}, "
                   f"有重排序命中率: {with_rerank_metrics['hit_rate']:.3f}")
        
        return comparison_result

    def _calculate_metrics(self, results: List[Dict], relevant_docs: List[Any]) -> Dict[str, float]:
        """
        计算评估指标
        
        Args:
            results: 搜索结果列表
            relevant_docs: 相关文档标识列表
            
        Returns:
            Dict[str, float]: 包含各种评估指标的字典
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

    async def run_batch_evaluation(self, 
                                 queries_file: str, 
                                 collection_id: str, 
                                 top_k: int = 10, 
                                 threshold: float = 0.7) -> Dict[str, Any]:
        """
        运行批量评估，使用查询文件中的多个查询进行评估
        
        Args:
            queries_file: 包含查询和相关文档信息的JSON文件路径
            collection_id: 集合ID
            top_k: 返回的最大结果数量
            threshold: 相似度阈值
            
        Returns:
            Dict[str, Any]: 批量评估结果汇总
        """
        logger.info(f"开始批量评估 - 查询文件: {queries_file}, 集合: {collection_id}")
        
        # 读取查询文件
        with open(queries_file, 'r', encoding='utf-8') as f:
            queries_data = json.load(f)
        
        all_comparisons = []
        total_queries = len(queries_data)
        
        for i, query_item in enumerate(queries_data):
            query = query_item.get("query", "")
            relevant_docs = query_item.get("relevant_docs", [])
            
            logger.info(f"处理查询 {i+1}/{total_queries}: {query}")
            
            comparison = await self.compare_search_quality(
                query=query,
                collection_id=collection_id,
                top_k=top_k,
                threshold=threshold,
                relevant_docs=relevant_docs
            )
            
            all_comparisons.append(comparison)
        
        # 计算总体统计
        avg_without_rerank = self._calculate_average_metrics(
            [comp["results_without_rerank"]["metrics"] for comp in all_comparisons]
        )
        avg_with_rerank = self._calculate_average_metrics(
            [comp["results_with_rerank"]["metrics"] for comp in all_comparisons]
        )
        
        batch_result = {
            "summary": {
                "total_queries": total_queries,
                "collection_id": collection_id,
                "parameters": {
                    "top_k": top_k,
                    "threshold": threshold
                },
                "averages_without_rerank": avg_without_rerank,
                "averages_with_rerank": avg_with_rerank,
                "overall_improvements": {
                    "hit_rate_improvement": avg_with_rerank["hit_rate"] - avg_without_rerank["hit_rate"],
                    "recall_rate_improvement": avg_with_rerank["recall_rate"] - avg_without_rerank["recall_rate"],
                    "ndcg_improvement": avg_with_rerank["ndcg_score"] - avg_without_rerank["ndcg_score"],
                    "mrr_improvement": avg_with_rerank["mrr_score"] - avg_without_rerank["mrr_score"]
                }
            },
            "detailed_results": all_comparisons
        }
        
        # 保存批量评估结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"batch_evaluation_{collection_id}_{timestamp}.json"
        filepath = os.path.join(self.evaluation_results_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(batch_result, f, ensure_ascii=False, indent=2)
        
        logger.info(f"批量评估完成，结果保存至: {filepath}")
        
        return batch_result

    def _calculate_average_metrics(self, metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
        """
        计算多个指标集的平均值
        
        Args:
            metrics_list: 指标列表
            
        Returns:
            Dict[str, float]: 平均指标值
        """
        if not metrics_list:
            return {}
        
        avg_metrics = {}
        for key in metrics_list[0].keys():
            if isinstance(metrics_list[0][key], (int, float)):
                avg_metrics[key] = sum(m[key] for m in metrics_list) / len(metrics_list)
            else:
                avg_metrics[key] = metrics_list[0][key]  # 保留非数值类型的值
        
        return avg_metrics

    def save_evaluation_result(self, query: str, collection_id: str, result: Dict[str, Any]) -> str:
        """
        保存单次评估结果到JSON文件
        
        Args:
            query: 查询文本
            collection_id: 集合ID
            result: 评估结果
            
        Returns:
            str: 保存文件的路径
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # 使用查询的部分文本作为文件名的一部分
            query_part = query[:50].replace(" ", "_").replace("/", "_").replace("\\", "_")
            filename = f"evaluation_{collection_id}_{query_part}_{timestamp}.json"
            filepath = os.path.join(self.evaluation_results_dir, filename)
            
            evaluation_data = {
                "query": query,
                "collection_id": collection_id,
                "timestamp": datetime.now().isoformat(),
                "result": result
            }
            
            logger.info(f"保存评估结果到: {filepath}")
            
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(evaluation_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"成功保存评估结果到: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"保存评估结果时出错: {str(e)}")
            raise