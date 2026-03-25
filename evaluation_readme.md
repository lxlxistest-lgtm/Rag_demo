# RAG系统重排序评估模块

## 概述

本模块提供了评估重排序(reranking)功能对RAG系统检索质量影响的能力。通过对比启用和未启用重排序的搜索结果，可以量化重排序带来的改进。

## 功能特性

- **对比评估**: 同时运行启用和未启用重排序的搜索，对比结果质量
- **多种评估指标**:
  - Hit Rate (命中率): 检索结果中相关文档的比例
  - Recall Rate (召回率): 检索到的相关文档占所有相关文档的比例
  - NDCG (Normalized Discounted Cumulative Gain): 考虑排序位置的相关性评分
  - MRR (Mean Reciprocal Rank): 平均倒数排名
- **批量评估**: 支持对多个查询进行批量评估
- **结果保存**: 自动保存评估结果到文件

## 文件结构

```
backend/
└── services/
    └── evaluation_service.py  # 评估服务主模块
example_queries.json          # 示例查询文件
run_evaluation.py             # 评估运行脚本
evaluation_readme.md          # 本文档
06-evaluation-results/        # 评估结果保存目录
```

## 使用方法

### 1. 单个查询评估

```bash
python run_evaluation.py \
  --mode single \
  --query "Your search query here" \
  --collection "your-collection-id" \
  --top-k 10 \
  --threshold 0.7
```

### 2. 批量评估

```bash
python run_evaluation.py \
  --mode batch \
  --collection "your-collection-id" \
  --queries-file "path/to/your/queries.json" \
  --top-k 10 \
  --threshold 0.7
```

### 3. 自定义查询文件格式

查询文件应为JSON格式，包含查询和相关文档信息：

```json
[
  {
    "query": "What is the company's sustainability strategy?",
    "relevant_docs": [
      {"source": "document_name.json", "page": 1},
      {"source": "document_name.json", "page": 2}
    ]
  }
]
```

## 评估指标说明

- **Hit Rate**: 衡量检索结果中相关文档的比例，值越高表示检索精度越好
- **Recall Rate**: 衡量系统找到的相关文档占所有相关文档的比例，值越高表示召回越全面
- **NDCG**: 考虑了文档排序位置的相关性评分，值越高表示排序质量越好
- **MRR**: 衡量第一个相关文档的排名，值越高表示相关文档排名越靠前

## API接口

### EvaluationService类

主要方法：

- `compare_search_quality(query, collection_id, top_k, threshold, relevant_docs)`: 对比评估搜索质量
- `run_batch_evaluation(queries_file, collection_id, top_k, threshold)`: 批量评估
- `calculate_hit_rate(retrieved_docs, relevant_docs)`: 计算命中率
- `calculate_recall_rate(retrieved_docs, relevant_docs)`: 计算召回率
- `calculate_ndcg_score(retrieved_docs, relevant_docs, k)`: 计算NDCG分数
- `calculate_mrr_score(retrieved_docs, relevant_docs)`: 计算MRR分数

## 结果输出

评估结果会保存到 `06-evaluation-results/` 目录下，包含：

- 详细的对比结果
- 各项评估指标
- 改进程度统计
- 查询参数信息

## 注意事项

1. 确保向量数据库中有足够的文档用于评估
2. 相关文档信息需要准确标注，以便正确计算评估指标
3. 评估结果依赖于相关性判断的准确性
4. 重排序模型的性能会影响评估结果

## 依赖项

- Python 3.7+
- numpy
- scikit-learn (可选，用于某些评估指标)
- 项目其他依赖项