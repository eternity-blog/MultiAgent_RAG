"""
# config/settings.py
import os
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class DeepSeekConfig:
    API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key-here")
    API_URL: str = "https://api.deepseek.com"
    MODEL: str = "deepseek-chat"
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.3

@dataclass
class SystemConfig:
    MAX_RETRIEVAL: int = 3
    MAX_WORKERS: int = 5
    MAX_RETRIES: int = 3
    REQUEST_TIMEOUT: int = 30

@dataclass
class AgentConfig:
    NAVIGATION_AGENT_TEMP: float = 0.1
    DISEASE_AGENT_TEMP: float = 0.2
    SYMPTOM_AGENT_TEMP: float = 0.2
    EXAMINATION_AGENT_TEMP: float = 0.2
    TREATMENT_AGENT_TEMP: float = 0.2
    MECHANISM_AGENT_TEMP: float = 0.2
    CROSS_DIMEN_FUSION_TEMP: float = 0.3


# 配置实例
DEEPSEEK_CONFIG = DeepSeekConfig()
SYSTEM_CONFIG = SystemConfig()
AGENT_CONFIG = AgentConfig()
"""

# config/settings.py
import os
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class LocalModelConfig:
    # Ollama 配置
    API_URL: str = "http://localhost:11434/v1"  # Ollama的OpenAI兼容端点
    MODEL: str = "qwen3:8b"  # Ollama中的模型名称
    API_KEY: str = "ollama"  # Ollama不需要真实的API密钥，但需要非空值
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.1 # 推理模型温度需要更低

@dataclass
class SystemConfig:
    MAX_RETRIEVAL: int = 3
    MAX_WORKERS: int = 5
    MAX_RETRIES: int = 3
    REQUEST_TIMEOUT: int = 180  # 本地模型可能需要更长的超时时间

@dataclass
class AgentConfig:
    NAVIGATION_AGENT_TEMP: float = 0.1
    DISEASE_AGENT_TEMP: float = 0.2
    SYMPTOM_AGENT_TEMP: float = 0.2
    EXAMINATION_AGENT_TEMP: float = 0.2
    TREATMENT_AGENT_TEMP: float = 0.2
    MECHANISM_AGENT_TEMP: float = 0.2
    CROSS_DIMEN_FUSION_TEMP: float = 0.25


# 配置实例 - 使用本地模型配置
LOCAL_MODEL_CONFIG = LocalModelConfig()
SYSTEM_CONFIG = SystemConfig()
AGENT_CONFIG = AgentConfig()