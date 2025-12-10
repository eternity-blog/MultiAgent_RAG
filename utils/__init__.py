# utils/__init__.py

from .SubQueries_Generate_Prompts import DISEASE_PROMPT, SYMPTOM_PROMPT, EXAMINATION_PROMPT, TREATMENT_PROMPT, MECHANISM_PROMPT
from .DataLoader import QADataset, MedDDxLoader
from .Gen_Triples import _Gen_Rev2_Triples
from .Gen_FinalAnswer import _Gen_FinalAnswer


DIMENSION_PROMPTS = {
    "disease": DISEASE_PROMPT,
    "symptom": SYMPTOM_PROMPT,
    "examination": EXAMINATION_PROMPT,
    "treatment": TREATMENT_PROMPT,
    "mechanism": MECHANISM_PROMPT
}

__all__ = [
    'DIMENSION_PROMPTS',
    'DISEASE_PROMPT',
    'SYMPTOM_PROMPT',
    'EXAMINATION_PROMPT',
    'TREATMENT_PROMPT',
    'MECHANISM_PROMPT',
    'QADataset',
    'MedDDxLoader',
    '_Gen_Rev2_Triples',
    '_Gen_FinalAnswer'
]