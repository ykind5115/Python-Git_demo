"""
LLM服务封装
"""
from openai import OpenAI
from base import logger, Config
from exceptions import LLMError
from typing import Optional


class LLMService:
    """LLM服务类，封装LLM调用"""
    
    def __init__(self):
        self.config = Config()
        self.client = OpenAI(
            api_key=self.config.DASHSCOPE_API_KEY,
            base_url=self.config.DASHSCOPE_BASE_URL
        )
        self.model = self.config.LLM_MODEL
        logger.info(f"LLM服务初始化完成，模型: {self.model}")
    
    def __call__(self, prompt: str, temperature: float = 0.1) -> str:
        """
        调用LLM生成回答
        
        Args:
            prompt: 提示词
            temperature: 温度参数
            
        Returns:
            LLM生成的回答
        """
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature
            )
            if completion.choices:
                return completion.choices[0].message.content.strip()
            else:
                raise LLMError("LLM返回空结果")
        except Exception as e:
            logger.error(f"LLM调用失败: {str(e)}")
            raise LLMError(f"LLM调用失败: {str(e)}")

