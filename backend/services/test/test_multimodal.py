import fitz  # PyMuPDF
from unstructured.partition.pdf import partition_pdf
import pytesseract
from PIL import Image
import io
import json
import logging
from datetime import datetime
from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

class ChunkingService:
    """文本分块服务"""
    def chunk_text(self, page_map, method="by_paragraphs", chunk_size=1000):
        chunks = []
        for page_data in page_map:
            text = page_data["text"]
            page_num = page_data["page"]
            if method == "by_pages":
                chunks.append({
                    "content": text,
                    "metadata": {
                        "chunk_id": len(chunks)+1,
                        "page_number": page_num,
                        "page_range": str(page_num),
                        "word_count": len(text.split())
                    }
                })
            elif method == "fixed_size":
                for chunk_text in self._fixed_size_chunks(text, chunk_size):
                    chunks.append({
                        "content": chunk_text["text"],
                        "metadata": {
                            "chunk_id": len(chunks)+1,
                            "page_number": page_num,
                            "page_range": str(page_num),
                            "word_count": len(chunk_text["text"].split())
                        }
                    })
            elif method in ["by_paragraphs", "by_sentences"]:
                splitter = self._paragraph_chunks if method=="by_paragraphs" else self._sentence_chunks
                for chunk_text in splitter(text):
                    chunks.append({
                        "content": chunk_text["text"],
                        "metadata": {
                            "chunk_id": len(chunks)+1,
                            "page_number": page_num,
                            "page_range": str(page_num),
                            "word_count": len(chunk_text["text"].split())
                        }
                    })
        return chunks

    def _fixed_size_chunks(self, text, chunk_size):
        chunks = []
        words = text.split()
        current_chunk = []
        current_length = 0
        for word in words:
            word_length = len(word) + (1 if current_length>0 else 0)
            if current_length + word_length > chunk_size and current_chunk:
                chunks.append({"text": " ".join(current_chunk)})
                current_chunk = []
                current_length = 0
            current_chunk.append(word)
            current_length += word_length
        if current_chunk:
            chunks.append({"text": " ".join(current_chunk)})
        return chunks

    def _paragraph_chunks(self, text):
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        return [{"text": p} for p in paragraphs]

    def _sentence_chunks(self, text):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=[".", "!", "?", "\n", " "]
        )
        return [{"text": t} for t in splitter.split_text(text)]


def load_pdf_multimodal_and_chunk(file_path, strategy="fast", chunking_strategy="by_paragraphs", chunking_options=None):
    """
    多模态 PDF 加载 + 文本分块
    返回统一数据结构
    """
    if chunking_options is None:
        chunking_options = {}
    
    try:
        # 1️⃣ 分割 PDF
        strategy_params = {
            "fast": {"strategy": "fast"},
            "hi_res": {"strategy": "hi_res"},
            "ocr_only": {"strategy": "ocr_only"}
        }
        params = strategy_params.get(strategy, {"strategy":"fast"})
        elements = partition_pdf(file_path, **params)
        
        multimodal_blocks = []
        pages = set()
        
        for elem in elements:
            metadata = getattr(elem, 'metadata', None)
            page_number = getattr(metadata, 'page_number', None) if metadata else None
            if page_number is None:
                continue
            pages.add(page_number)
            
            elem_type = elem.__class__.__name__
            content = str(elem)

            # 图片 OCR
            if elem_type.lower() in ["image", "imageelement"]:
                try:
                    image_data = getattr(elem, 'image', None)
                    if image_data:
                        image = Image.open(io.BytesIO(image_data))
                        content = pytesseract.image_to_string(image, lang="eng+chi_sim").strip()
                except Exception as e:
                    logger.warning(f"OCR failed on page {page_number}: {e}")
                    content = ""

            # 表格（原样保留）
            if elem_type.lower() in ["table", "tableelement"]:
                content = str(elem)

            # metadata 序列化
            cleaned_metadata = {}
            if metadata:
                for key, value in metadata.__dict__.items():
                    if key == "_known_field_names":
                        continue
                    try:
                        json.dumps({key:value})
                        cleaned_metadata[key] = value
                    except:
                        cleaned_metadata[key] = str(value)
            cleaned_metadata.update({
                "element_type": elem_type,
                "id": str(getattr(elem, 'id', None)),
                "category": str(getattr(elem, 'category', None))
            })

            multimodal_blocks.append({
                "type": elem_type,
                "content": content,
                "page": page_number,
                "metadata": cleaned_metadata
            })

        total_pages = max(pages) if pages else 0

        # 2️⃣ 文本块 chunking
        text_page_map = [
            {"page": b["page"], "text": b["content"]}
            for b in multimodal_blocks if b["type"].lower() in ["text", "paragraphelement"]
        ]
        chunk_service = ChunkingService()
        text_chunks = chunk_service.chunk_text(
            page_map=text_page_map,
            method=chunking_strategy,
            chunk_size=chunking_options.get("max_characters", 1000)
        )

        # 3️⃣ 非文本块保留
        non_text_chunks = [
            {"content": b["content"], "metadata": b["metadata"]}
            for b in multimodal_blocks if b["type"].lower() not in ["text", "paragraphelement"]
        ]

        # 4️⃣ 统一输出
        unified_blocks = text_chunks + non_text_chunks

        return {
            "total_pages": total_pages,
            "total_blocks": len(unified_blocks),
            "blocks": unified_blocks
        }

    except Exception as e:
        logger.error(f"Multimodal + chunking error: {e}")
        raise


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        result = load_pdf_multimodal_and_chunk(file_path)
        print(f"Processed {result['total_pages']} pages")
        print(f"Total blocks: {result['total_blocks']}")