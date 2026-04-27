import os
from datetime import datetime
from typing import List

# Docling 核心组件
from docling.document_converter import DocumentConverter
from docling.chunking import HierarchicalChunker
from langchain_core.documents import Document

from base import logger, Config

conf = Config()


class DoclingProcessor:
    def __init__(self):
        # 1. 初始化转换器：Docling 会自动处理 PDF, Docx, PPT, HTML 等
        self.converter = DocumentConverter()

        # 2. 初始化层级切分器：它基于文档的物理结构（如标题、段落）切分
        # chunk_size 在这里代表目标字符数，它会尽量保证语义完整
        self.chunker = HierarchicalChunker(
            max_tokens=conf.PARENT_CHUNK_SIZE,
            merge_peers=True
        )

    def load_and_process(self, directory_path: str) -> List[Document]:
        all_chunks = []
        source = os.path.basename(directory_path).replace("_data", "")

        # 遍历目录
        for root, _, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                # 检查 Docling 是否支持该格式
                # Docling 原生支持 .pdf, .docx, .pptx, .md, .html 等
                if not any(file.lower().endswith(ext) for ext in [".pdf", ".docx", ".pptx", ".md", ".png", ".jpg"]):
                    continue

                try:
                    logger.info(f"正在使用 Docling 解析: {file_path}")

                    # 3. 转换文档：Docling 内部处理 OCR 和 布局分析
                    result = self.converter.convert(file_path)
                    doc_logic_model = result.document  # 获取文档逻辑模型

                    # 4. 执行层级切分
                    # Docling 的 chunker 会返回带层级信息的块
                    docling_chunks = self.chunker.chunk(doc_logic_model)

                    for i, chunk in enumerate(docling_chunks):
                        # 提取元数据
                        # Docling 提供非常丰富的元数据，如 heading_hierarchy (标题路径)
                        metadata = {
                            "source": source,
                            "file_path": file_path,
                            "timestamp": datetime.now().isoformat(),
                            "heading_path": " > ".join(
                                [h.text for h in chunk.meta.headings]) if chunk.meta.headings else "",
                            "doc_id": f"{source}_{i}",
                            "page_numbers": [p.page_no for p in
                                             chunk.meta.doc_items[0].prov] if chunk.meta.doc_items else []
                        }

                        # 转换为 LangChain 的 Document 格式
                        # chunk.text 是提取出的文本，如果是表格，它会自动转为 Markdown 表格
                        lc_doc = Document(
                            page_content=self.chunker.serialize(chunk),  # 获取序列化后的内容
                            metadata=metadata
                        )
                        all_chunks.append(lc_doc)

                    logger.info(f"成功处理文件: {file_path}, 产生块数量: {len(list(docling_chunks))}")

                except Exception as e:
                    logger.error(f"Docling 处理 {file_path} 失败: {str(e)}")

        return all_chunks


if __name__ == '__main__':
    import sys
    processor = DoclingProcessor()
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'ai_data')
    chunks = processor.load_and_process(data_dir)
    print(f"总计切分块数: {len(chunks)}")
    if chunks:
        print(f"首块示例内容:\n{chunks[0].page_content}")
        print(f"首块元数据: {chunks[0].metadata}")