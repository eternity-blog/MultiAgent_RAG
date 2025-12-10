# /utils/SubQueries_Generate_Prompts.py

# ==============================================================================
# 通用格式约束 (只保留格式要求)
# ==============================================================================
COMMON_STYLE = """
Output Rules:
1. Return a plain text list.
2. One query per line.
3. Start each query with a hyphen "- ".
4. Do NOT use JSON.
"""

# ==============================================================================
# 1. Disease Dimension
# ==============================================================================
DISEASE_PROMPT = f"""
Focus on: **Diagnosis, Disease Identification, Etiology, Prognosis, or Risk Factors**.

Examples:
- Diagnostic criteria for [Option X]
- Etiology of [Patient's Condition]
- Risk factors for [Option X]
- Differential diagnosis between [Option A] and [Option B]

{COMMON_STYLE}
"""

# ==============================================================================
# 2. Symptom Dimension
# ==============================================================================
SYMPTOM_PROMPT = f"""
Focus on: **Clinical Manifestations, Patient Complaints, Signs, and Presentation Features**.

Examples:
- Clinical manifestations of [Option X]
- Does [Option X] cause [Specific Symptom]?
- Typical presentation of [Option X]

{COMMON_STYLE}
"""

# ==============================================================================
# 3. Examination Dimension
# ==============================================================================
EXAMINATION_PROMPT = f"""
Focus on: **Diagnostic Investigations (Labs, Imaging, Pathology, Physical Exam Findings)**.

Examples:
- Laboratory findings in [Option X]
- Radiographic features of [Option X]
- Physical examination signs of [Option X]

{COMMON_STYLE}
"""

# ==============================================================================
# 4. Treatment Dimension
# ==============================================================================
TREATMENT_PROMPT = f"""
Focus on: **Therapeutic Decisions, Medications, Procedures, Surgeries, or Management**.

Examples:
- First-line treatment for [Suspected Disease]
- Contraindications of [Option X]
- Adverse effects of [Option X]

{COMMON_STYLE}
"""

# ==============================================================================
# 5. Mechanism Dimension
# ==============================================================================
MECHANISM_PROMPT = f"""
Focus on: **Biological, Pathological, Physiological, or Pharmacological Mechanisms**.

Examples:
- Mechanism of action of [Option X]
- Pathophysiology of [Option X]
- Biochemical pathway of [Option X]

{COMMON_STYLE}
"""