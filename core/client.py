# core/client.py
import logging
import backoff
from typing import List, Dict, Tuple, Any
from openai import OpenAI

from config import DEEPSEEK_CONFIG, SYSTEM_CONFIG

logger = logging.getLogger("DeepSeekClient")


class DeepSeekClient:
    def __init__(self):
        self._validate_api_key(DEEPSEEK_CONFIG.API_KEY)
        self.client = OpenAI(
            api_key=DEEPSEEK_CONFIG.API_KEY, 
            base_url=DEEPSEEK_CONFIG.API_URL
        )
        logger.info(f"初始化DeepSeek客户端，使用base_url: {DEEPSEEK_CONFIG.API_URL}")
    
    def _validate_api_key(self, api_key: str):
        if not api_key or api_key == "your-deepseek-api-key-here":
            raise ValueError("API密钥未设置或仍为默认值，请设置DEEPSEEK_API_KEY环境变量")
    
    @backoff.on_exception(
        backoff.expo,
        (Exception,),
        max_tries=SYSTEM_CONFIG.MAX_RETRIES,
        max_time=SYSTEM_CONFIG.REQUEST_TIMEOUT
    )
    def chat_completion(self, messages: List[Dict], temperature: float = None, max_tokens: int = None) -> Tuple[str, Dict[str, Any]]:
        if temperature is None:
            temperature = DEEPSEEK_CONFIG.TEMPERATURE
        if max_tokens is None:
            max_tokens = DEEPSEEK_CONFIG.MAX_TOKENS
            
        try:
            logger.info(f"发送请求到DeepSeek API，消息数量: {len(messages)}")
            
            response = self.client.chat.completions.create(
                model=DEEPSEEK_CONFIG.MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False
            )

            # 从响应中提取内容
            content = response.choices[0].message.content
            logger.info(f"API调用成功，响应长度: {len(content)} 字符")

            # 返回响应和元数据
            metadata = {
                "model": getattr(response, 'model', 'unknown'),
                "usage": getattr(response, 'usage', {}),
                "created": getattr(response, 'created', None)
            }
            
            return content, metadata
            
        except Exception as e:
            logger.error(f"DeepSeek API调用失败: {e}")
            
            if "401" in str(e):
                raise Exception("API认证失败 (401)。请检查: 1) API密钥是否正确 2) API密钥是否过期 3) 账户是否有足够余额")
            elif "429" in str(e):
                raise Exception("API调用频率超限 (429)，请稍后重试")
            elif "timeout" in str(e).lower():
                raise Exception("API请求超时，请检查网络连接")
            else:
                raise