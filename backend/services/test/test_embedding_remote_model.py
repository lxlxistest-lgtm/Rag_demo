import os
import json
from openai import OpenAI

# -------- JSON 文件路径 --------
json_path = "/home/lxlxis/rag-project01-framework/backend/02-embedded-docs/2501_DeepSeek_R1_openai_20250214164811.json"

# -------- 检查文件 --------
print("当前工作目录:", os.getcwd())
print("文件存在吗:", os.path.exists(json_path))
if not os.path.exists(json_path):
    raise FileNotFoundError(f"找不到文件: {json_path}")

# -------- 读取 JSON --------
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# -------- 提取文本 --------
# 这里我们从 chunked_doc_name 或 filename 提取做测试
text_input = []
if "chunked_doc_name" in data:
    text_input.append(data["chunked_doc_name"])
if "filename" in data:
    text_input.append(data["filename"])

print("文本条数:", len(text_input))
if len(text_input) > 0:
    print("前一条文本内容:", text_input[0])

# -------- 配置 DashScope / OpenAI 客户端 --------
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# -------- 调用 embeddings API --------
try:
    completion = client.embeddings.create(
        model="text-embedding-v4",
        input=text_input
    )
    print("Embedding 返回成功，向量长度:", len(completion.data[0].embedding))
except Exception as e:
    print("Error creating embeddings:", e)