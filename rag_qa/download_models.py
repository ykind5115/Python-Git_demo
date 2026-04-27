import os
import sys
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel
from sentence_transformers import CrossEncoder

proxy = os.getenv('HTTP_PROXY') or os.getenv('HTTPS_PROXY')
if proxy:
    os.environ['HTTP_PROXY'] = proxy
    os.environ['HTTPS_PROXY'] = proxy

# 模型路径
models_dir = os.path.join(os.path.dirname(__file__), 'models')

# 确保模型目录存在
os.makedirs(models_dir, exist_ok=True)

# 模型列表
models = [
    {
        'name': 'bert-base-chinese',
        'path': os.path.join(models_dir, 'bert-base-chinese'),
        'type': 'bert'
    },
    {
        'name': 'BAAI/bge-m3',
        'path': os.path.join(models_dir, 'bge-m3'),
        'type': 'bge-m3'
    },
    {
        'name': 'BAAI/bge-reranker-large',
        'path': os.path.join(models_dir, 'bge-reranker-large'),
        'type': 'reranker'
    }
]

def download_model(model):
    print(f"开始下载模型: {model['name']}")
    print(f"保存路径: {model['path']}")
    
    try:
        if model['type'] == 'bert':
            # 下载 BERT 模型和分词器
            tokenizer = AutoTokenizer.from_pretrained(model['name'])
            model_obj = AutoModelForSequenceClassification.from_pretrained(model['name'], num_labels=2)
            tokenizer.save_pretrained(model['path'])
            model_obj.save_pretrained(model['path'])
        elif model['type'] == 'bge-m3':
            # 使用 transformers 直接下载 BGE-M3 模型
            tokenizer = AutoTokenizer.from_pretrained(model['name'])
            model_obj = AutoModel.from_pretrained(model['name'])
            tokenizer.save_pretrained(model['path'])
            model_obj.save_pretrained(model['path'])
        elif model['type'] == 'reranker':
            # 下载重排序模型
            reranker = CrossEncoder(model['name'])
            reranker.save(model['path'])
        
        print(f"模型 {model['name']} 下载完成！")
    except Exception as e:
        print(f"下载模型 {model['name']} 失败: {str(e)}")

if __name__ == "__main__":
    print("开始下载模型...")
    for model in models:
        download_model(model)
    print("所有模型下载完成！")
