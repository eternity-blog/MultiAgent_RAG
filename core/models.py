# core/models.py
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Optional, Tuple, Any


class ErrorSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium" 
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class AgentResponse:
    success: bool
    data: Dict[str, Any]
    error: Optional[str] = None
    error_severity: Optional[ErrorSeverity] = None
    metadata: Optional[Dict[str, Any]] = None
    processing_time: Optional[float] = None

#@dataclass
#class QueryAnalysisResult:
 #   original_query: str
  #  sub_queries: Dict[str, List[str]]
   # confidence_scores: Dict[str, float]