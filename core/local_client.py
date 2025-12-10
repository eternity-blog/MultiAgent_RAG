# core/local_client.py
import logging
import backoff
from typing import List, Dict, Tuple, Any
from abc import ABC, abstractmethod
from openai import OpenAI

from config import LOCAL_MODEL_CONFIG, SYSTEM_CONFIG

logger = logging.getLogger("LocalModelClient")


class BaseLLMClient(ABC):
    """LLM客户端基础接口"""
    
    @abstractmethod
    def chat_completion(self, messages: List[Dict], temperature: float = None, max_tokens: int = None) -> Tuple[str, Dict[str, Any]]:
        """聊天补全接口"""
        pass


class LocalModelClient(BaseLLMClient):
    """本地模型客户端 - 使用Ollama服务"""
    
    def __init__(self):
        self.client = OpenAI(
            api_key=LOCAL_MODEL_CONFIG.API_KEY,
            base_url=LOCAL_MODEL_CONFIG.API_URL
        )
        logger.info(f"初始化本地模型客户端，使用base_url: {LOCAL_MODEL_CONFIG.API_URL}")
        logger.info(f"使用模型: {LOCAL_MODEL_CONFIG.MODEL}")
    
    @backoff.on_exception(
        backoff.expo,
        (Exception,),
        max_tries=SYSTEM_CONFIG.MAX_RETRIES,
        max_time=SYSTEM_CONFIG.REQUEST_TIMEOUT
    )
    
    def chat_completion(self, messages: List[Dict], temperature: float = None, max_tokens: int = None) -> Tuple[str, Dict[str, Any]]:
        
        if temperature is None:
            temperature = LOCAL_MODEL_CONFIG.TEMPERATURE
        if max_tokens is None:
            max_tokens = LOCAL_MODEL_CONFIG.MAX_TOKENS
            
        try:
            logger.info(f"发送请求到本地模型，消息数量: {len(messages)}")
            
            response = self.client.chat.completions.create(
                model=LOCAL_MODEL_CONFIG.MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False
            )

            # 从响应中提取内容
            content = response.choices[0].message.content
            logger.info(f"本地模型调用成功，响应长度: {len(content)} 字符")

            # 返回响应和元数据
            metadata = {
                "model": getattr(response, 'model', 'unknown'),
                "usage": getattr(response, 'usage', {}),
                "created": getattr(response, 'created', None)
            }
            
            return content, metadata
            
        except Exception as e:
            logger.error(f"本地模型调用失败: {e}")
            
            # 针对本地模型的特定错误处理
            if "ConnectionError" in str(e) or "Failed to connect" in str(e):
                raise Exception("无法连接到本地模型服务器。请确保Ollama服务正在运行: `ollama serve`")
            elif "model not found" in str(e).lower():
                raise Exception(f"模型 {LOCAL_MODEL_CONFIG.MODEL} 未找到。请先拉取模型: `ollama pull {LOCAL_MODEL_CONFIG.MODEL}`")
            elif "timeout" in str(e).lower():
                raise Exception("本地模型请求超时，可能需要增加超时时间或检查模型性能")
            else:
                raise Exception(f"本地模型错误: {str(e)}")