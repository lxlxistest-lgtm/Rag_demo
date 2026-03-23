#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试loading_service.py的功能
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.loading_service import LoadingService
import json

def test_loading_service():
    # 创建LoadingService实例
    loader = LoadingService()
    
    # 定义PDF文件路径
    pdf_path = "backend/services/test/2026-id-4-german.pdf"
    
    print(f"开始测试加载PDF: {pdf_path}")
    
    # 测试不同的加载方法
    methods = ["pymupdf", "pypdf", "pdfplumber"]
    
    for method in methods:
        try:
            print(f"\n--- 测试 {method} 方法 ---")
            
            # 加载PDF
            text = loader.load_pdf(pdf_path, method=method)
            print(f"成功加载PDF，总页数: {loader.get_total_pages()}")
            print(f"页面映射数量: {len(loader.get_page_map())}")
            
            # 准备保存的数据
            filename = os.path.basename(pdf_path)
            chunks = loader.get_page_map()  # 使用页面映射作为chunks
            metadata = {"total_pages": loader.get_total_pages()}
            
            # 保存文档
            saved_path = loader.save_document(
                filename=filename,
                chunks=chunks,
                metadata=metadata,
                loading_method=method
            )
            
            print(f"文档已保存至: {saved_path}")
            
            # 验证保存的文件格式
            with open(saved_path, 'r', encoding='utf-8') as f:
                saved_data = json.load(f)
            
            print(f"保存的文档信息:")
            print(f"  - 文件名: {saved_data['filename']}")
            print(f"  - 总块数: {saved_data['total_chunks']}")
            print(f"  - 总页数: {saved_data['total_pages']}")
            print(f"  - 加载方法: {saved_data['loading_method']}")
            
            # 检查第一个chunk的格式
            if saved_data['chunks']:
                first_chunk = saved_data['chunks'][0]
                print(f"  - 第一个chunk格式检查:")
                print(f"    - 是否包含'content'字段: {'content' in first_chunk}")
                print(f"    - 是否包含'metadata'字段: {'metadata' in first_chunk}")
                if 'metadata' in first_chunk:
                    print(f"    - metadata中是否包含'chunk_id': {'chunk_id' in first_chunk['metadata']}")
                    print(f"    - metadata中是否包含'page_number': {'page_number' in first_chunk['metadata']}")
                    print(f"    - metadata中是否包含'page_range': {'page_range' in first_chunk['metadata']}")
                    print(f"    - metadata中是否包含'word_count': {'word_count' in first_chunk['metadata']}")
            
            print(f"  - 格式验证完成 ✓")
            
        except Exception as e:
            print(f"测试 {method} 方法时出错: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("\n--- 测试完成 ---")

if __name__ == "__main__":
    test_loading_service()