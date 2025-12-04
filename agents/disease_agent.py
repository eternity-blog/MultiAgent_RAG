# agents/disease_agent.py
from typing import List, Dict

# from core import BaseMedicalAgent, DeepSeekClient, AgentResponse
from core import BaseMedicalAgent, LocalModelClient, AgentResponse
from config import AGENT_CONFIG


class DiseaseAgent(BaseMedicalAgent):
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "DiseaseAgent", "disease")
    """
    def __init__(self, llm_client: LocalModelClient):
        super().__init__(llm_client, "DiseaseAgent", "disease")
    
    
    def process(self, original_query: str, options: Dict[str, str]) -> AgentResponse:
        
        return self._process_dimension_analysis(
            original_query, options, AGENT_CONFIG.DISEASE_AGENT_TEMP
        )