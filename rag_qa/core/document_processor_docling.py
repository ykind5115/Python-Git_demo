from pathlib import Path
import torch
from importlib.metadata import version

from docling.document_converter import DocumentConverter
from docling.chunking import HierarchicalChunker


def process_multimodal_pdf(file_path: str):
    # ========= 设备信息 =========
    if torch.cuda.is_available():
        print(f"【设备状态】: ✅ CUDA可用 - GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("【设备状态】: ❌ CUDA不可用 - 使用CPU")

    # ========= 初始化 Docling =========
    print("初始化 DocumentConverter（如需模型会自动下载）")
    converter = DocumentConverter()

    # ========= 解析 PDF =========
    print(f"正在解析文档: {file_path}")
    result = converter.convert(file_path)

    # ========= 分层切分 =========
    chunker = HierarchicalChunker()
    chunks = chunker.chunk(result.document)

    processed = []

    for i, chunk in enumerate(chunks):
        metadata = extract_chunk_metadata(chunk, file_path, i)

        processed.append({
            "content": chunk.text,
            "metadata": metadata
        })

        print(f"\n--- Chunk {i} ---")
        print(f"【内容预览】: {chunk.text[:150]}...")

    return processed
def extract_chunk_metadata(chunk, file_path, chunk_id):
    metadata = {
        "chunk_id": chunk_id,
        "source": file_path,
    }

    # ---------- 页码 / 位置信息 ----------
    # docling 2.6+：chunk 级别通常已经没有 provenance
    # 有些版本会放在 metadata 里
    if hasattr(chunk, "metadata") and isinstance(chunk.metadata, dict):
        prov = chunk.metadata.get("provenance") or chunk.metadata.get("prov")
        if prov:
            metadata["page_numbers"] = [
                p.get("page_no") for p in prov if isinstance(p, dict) and "page_no" in p
            ]

        # ---------- headings ----------
        headings = chunk.metadata.get("headings")
        if headings:
            metadata["headings"] = headings

    return metadata

if __name__ == "__main__":
    import sys
    import os

    print("=== 运行环境检查 ===")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    try:
        print(f"docling版本: {version('docling')}")
    except Exception:
        print("docling版本: 未知")

    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'LLM基础知识.pdf')
    print(f"\nPDF路径: {pdf_path}")

    chunks = process_multimodal_pdf(pdf_path)
    print(f"\n✅ 处理完成，总分块数: {len(chunks)}")
