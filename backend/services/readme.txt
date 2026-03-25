RAG项目Backend Services架构流程图

1. Loading Service (loading_service.py)
   ↓
   加载文档（支持多种格式：PDF, DOCX, TXT, HTML, EPUB, PAGES）
   ↓
   保存加载结果到JSON文件
   ↓
2. Chunking Service (chunking_service.py)
   ↓
   文档分块（支持多种分块策略：按页面、固定大小、递归、语义、按标题）
   ↓
   保存分块结果到JSON文件
   ↓
3. Embedding Service (embedding_service.py)
   ↓
   文本嵌入（支持多种嵌入模型：OpenAI, HuggingFace, Bedrock, Ollama）
   ↓
   保存嵌入结果到JSON文件
   ↓
4. Vector Store Service (vector_store_service.py)
   ↓
   向量存储（使用Milvus存储向量和元数据）
   ↓
   创建和管理集合
   ↓
5. Search Service (search_service.py)
   ↓
   向量检索（根据查询进行相似性搜索）
   ↓
   应用阈值和词数过滤
   ↓
   返回搜索结果
   ↓
6. Generation Service (generation_service.py)
   ↓
   内容生成（使用多种模型：HuggingFace, OpenAI, DeepSeek）
   ↓
   基于搜索结果和查询生成响应
   ↓
   保存生成结果到JSON文件

数据流向：
原始文档 → Loading → Chunking → Embedding → Vector Store → Search → Generation → 最终响应

各服务均为单例模式，通过相应的get_instance()方法获取实例。