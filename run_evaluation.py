#!/usr/bin/env python3
"""
RAG系统重排序评估脚本
该脚本演示如何使用EvaluationService来评估重排序对检索质量的影响
"""

import asyncio
import argparse
import sys
import os
from pathlib import Path

# 添加backend目录到Python路径
sys.path.insert(0, str(Path(__file__).parent / "backend"))

from services.evaluation_service import EvaluationService


async def run_single_query_evaluation(evaluator, query, collection_id, top_k=10, threshold=0.7, relevant_docs=None):
    """
    运行单个查询的评估
    """
    print(f"\n🔍 开始评估查询: '{query}'")
    print("="*60)
    
    # 运行对比评估
    result = await evaluator.compare_search_quality(
        query=query,
        collection_id=collection_id,
        top_k=top_k,
        threshold=threshold,
        relevant_docs=relevant_docs or []
    )
    
    # 输出结果
    print(f"📊 评估结果:")
    print(f"   集合: {collection_id}")
    print(f"   参数: top_k={top_k}, threshold={threshold}")
    
    print(f"\n📈 无重排序结果:")
    print(f"   • 命中率 (Hit Rate): {result['results_without_rerank']['metrics']['hit_rate']:.3f}")
    print(f"   • 召回率 (Recall Rate): {result['results_without_rerank']['metrics']['recall_rate']:.3f}")
    print(f"   • NDCG分数: {result['results_without_rerank']['metrics']['ndcg_score']:.3f}")
    print(f"   • MRR分数: {result['results_without_rerank']['metrics']['mrr_score']:.3f}")
    
    print(f"\n📈 有重排序结果:")
    print(f"   • 命中率 (Hit Rate): {result['results_with_rerank']['metrics']['hit_rate']:.3f}")
    print(f"   • 召回率 (Recall Rate): {result['results_with_rerank']['metrics']['recall_rate']:.3f}")
    print(f"   • NDCG分数: {result['results_with_rerank']['metrics']['ndcg_score']:.3f}")
    print(f"   • MRR分数: {result['results_with_rerank']['metrics']['mrr_score']:.3f}")
    
    print(f"\n✨ 改进效果:")
    improvement = result['improvement']
    print(f"   • 命中率提升: {improvement['hit_rate_improvement']:+.3f}")
    print(f"   • 召回率提升: {improvement['recall_rate_improvement']:+.3f}")
    print(f"   • NDCG提升: {improvement['ndcg_improvement']:+.3f}")
    print(f"   • MRR提升: {improvement['mrr_improvement']:+.3f}")
    
    # 保存结果
    filepath = evaluator.save_evaluation_result(query, collection_id, result)
    print(f"\n💾 结果已保存至: {filepath}")
    
    return result


async def run_batch_evaluation(evaluator, queries_file, collection_id, top_k=10, threshold=0.7):
    """
    运行批量评估
    """
    print(f"\n🔄 开始批量评估")
    print(f"📁 查询文件: {queries_file}")
    print(f"📦 集合: {collection_id}")
    print("="*60)
    
    # 运行批量评估
    result = await evaluator.run_batch_evaluation(
        queries_file=queries_file,
        collection_id=collection_id,
        top_k=top_k,
        threshold=threshold
    )
    
    # 输出汇总结果
    summary = result['summary']
    print(f"\n📊 批量评估汇总:")
    print(f"   总查询数: {summary['total_queries']}")
    print(f"   集合: {summary['collection_id']}")
    print(f"   参数: top_k={summary['parameters']['top_k']}, threshold={summary['parameters']['threshold']}")
    
    print(f"\n📈 无重排序平均指标:")
    avg_without = summary['averages_without_rerank']
    print(f"   • 平均命中率: {avg_without['hit_rate']:.3f}")
    print(f"   • 平均召回率: {avg_without['recall_rate']:.3f}")
    print(f"   • 平均NDCG: {avg_without['ndcg_score']:.3f}")
    print(f"   • 平均MRR: {avg_without['mrr_score']:.3f}")
    
    print(f"\n📈 有重排序平均指标:")
    avg_with = summary['averages_with_rerank']
    print(f"   • 平均命中率: {avg_with['hit_rate']:.3f}")
    print(f"   • 平均召回率: {avg_with['recall_rate']:.3f}")
    print(f"   • 平均NDCG: {avg_with['ndcg_score']:.3f}")
    print(f"   • 平均MRR: {avg_with['mrr_score']:.3f}")
    
    print(f"\n✨ 整体改进效果:")
    improvements = summary['overall_improvements']
    print(f"   • 命中率平均提升: {improvements['hit_rate_improvement']:+.3f}")
    print(f"   • 召回率平均提升: {improvements['recall_rate_improvement']:+.3f}")
    print(f"   • NDCG平均提升: {improvements['ndcg_improvement']:+.3f}")
    print(f"   • MRR平均提升: {improvements['mrr_improvement']:+.3f}")
    
    return result


async def main():
    parser = argparse.ArgumentParser(description='评估重排序对RAG系统检索质量的影响')
    parser.add_argument('--mode', choices=['single', 'batch'], default='single',
                       help='评估模式: single(单个查询) 或 batch(批量评估)')
    parser.add_argument('--query', type=str, help='要评估的查询语句 (单个查询模式)')
    parser.add_argument('--collection', type=str, required=True,
                       help='要查询的集合ID')
    parser.add_argument('--queries-file', type=str, default='example_queries.json',
                       help='包含查询的JSON文件路径 (批量评估模式)')
    parser.add_argument('--top-k', type=int, default=10,
                       help='返回的最大结果数量')
    parser.add_argument('--threshold', type=float, default=0.7,
                       help='相似度阈值')
    
    args = parser.parse_args()
    
    # 创建评估服务实例
    evaluator = EvaluationService()
    
    print("🎯 RAG系统重排序评估工具")
    print("="*60)
    
    if args.mode == 'single':
        if not args.query:
            print("❌ 错误: 单个查询模式需要 --query 参数")
            return 1
        
        await run_single_query_evaluation(
            evaluator=evaluator,
            query=args.query,
            collection_id=args.collection,
            top_k=args.top_k,
            threshold=args.threshold
        )
    else:  # batch mode
        if not os.path.exists(args.queries_file):
            print(f"❌ 错误: 查询文件不存在: {args.queries_file}")
            return 1
        
        await run_batch_evaluation(
            evaluator=evaluator,
            queries_file=args.queries_file,
            collection_id=args.collection,
            top_k=args.top_k,
            threshold=args.threshold
        )
    
    print("\n✅ 评估完成!")
    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)