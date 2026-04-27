"""
LLM服务封装 - 支持 MoonShot (OpenAI兼容) 和 DashScope 两种后端
"""
import os
import time

import httpx
from openai import OpenAI
from base import logger, Config
from exceptions import LLMError
from typing import Iterator

MAX_RETRIES = 3
RETRY_DELAY = 2


def _build_http_client(proxy: str = None) -> httpx.Client:
    if proxy:
        return httpx.Client(proxy=proxy, timeout=120.0, trust_env=False)
    return httpx.Client(timeout=120.0, trust_env=False)


class LLMService:
    """LLM服务类，封装LLM调用"""

    def __init__(self):
        self.config = Config()
        proxy = os.getenv("LLM_PROXY", "")

        if self.config.MOONSHOT_API_KEY:
            http_client = _build_http_client(proxy if proxy else None)
            self.client = OpenAI(
                api_key=self.config.MOONSHOT_API_KEY,
                base_url=self.config.MOONSHOT_BASE_URL,
                http_client=http_client,
            )
            self.model = self.config.LLM_MODEL or "kimi-k2.5"
            self._backend = "moonshot"
            logger.info(f"LLM服务初始化完成，模型: {self.model} (MoonShot)")
        elif self.config.DASHSCOPE_API_KEY:
            http_client = _build_http_client(proxy if proxy else None)
            self.client = OpenAI(
                api_key=self.config.DASHSCOPE_API_KEY,
                base_url=self.config.DASHSCOPE_BASE_URL,
                http_client=http_client,
            )
            self.model = self.config.LLM_MODEL
            self._backend = "dashscope"
            logger.info(f"LLM服务初始化完成，模型: {self.model} (DashScope)")
        else:
            raise LLMError("未配置任何LLM API密钥，请设置 MOONSHOT_API_KEY 或 DASHSCOPE_API_KEY")

    def _fix_temperature(self, temperature: float) -> float:
        if self._backend == "moonshot" and self.model.startswith("kimi-k2"):
            return 1.0
        return temperature

    def __call__(self, prompt: str, temperature: float = 0.1) -> str:
        temperature = self._fix_temperature(temperature)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个有用的助手。"},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                )
                if completion.choices:
                    return completion.choices[0].message.content.strip()
                raise LLMError("LLM返回空结果")
            except Exception as e:
                err_str = str(e)
                if "429" in err_str and attempt < MAX_RETRIES:
                    wait = RETRY_DELAY * attempt
                    logger.warning(f"LLM调用429限流，第{attempt}次重试，等待{wait}秒...")
                    time.sleep(wait)
                    continue
                logger.error(f"LLM调用失败: {e}")
                raise LLMError(f"LLM调用失败: {e}")

    def stream_tokens(self, prompt: str, temperature: float = 0.1) -> Iterator[str]:
        temperature = self._fix_temperature(temperature)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                stream = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个有用的助手。"},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                    stream=True,
                )
                for chunk in stream:
                    choice = chunk.choices[0] if chunk.choices else None
                    if not choice:
                        continue
                    delta = choice.delta
                    if delta and delta.content:
                        yield delta.content
                return
            except Exception as e:
                err_str = str(e)
                if "429" in err_str and attempt < MAX_RETRIES:
                    wait = RETRY_DELAY * attempt
                    logger.warning(f"LLM流式调用429限流，第{attempt}次重试，等待{wait}秒...")
                    time.sleep(wait)
                    continue
                logger.error(f"LLM流式调用失败: {e}")
                raise LLMError(f"LLM流式调用失败: {e}")
