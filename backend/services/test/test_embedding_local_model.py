import requests

host = "192.168.1.119"
port = 11434
model_name = "qwen3-embedding:latest"

resp = requests.post(
    f"http://{host}:{port}/v1/embeddings",
    json={"model": model_name, "input": "Hello world"}
)

print(resp.status_code)
print(resp.json())