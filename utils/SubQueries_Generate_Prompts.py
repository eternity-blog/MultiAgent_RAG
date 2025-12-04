# /utils/SubQueries_Generate_Prompts.py


DISEASE_PROMPT = """
Focus strictly on the *disease* dimension and generate sub-queries that help solve the original question.

Sub-queries must:
- Be contextually grounded in the clinical facts provided in the ORIGINAL QUESTION.
- Help answer the original question from a *disease-focused* perspective.
- Do not simply rephrase the original question; instead, formulate targeted queries strictly through the lens of the disease dimension.

Coverage scope (disease dimension):
- Diagnostic identification and differential diagnosis
- Etiology and common causes
- Epidemiology and risk factors
- Diagnostic criteria and disease classification
- Typical disease progression and prognosis

Style:
- Each sub-query must be a single question ending with "?"
- Keep each query concise (≤ 20–30 words)
- Produce queries that could retrieve reliable biomedical evidence
"""


SYMPTOM_PROMPT = """
Focus strictly on the *symptom* dimension and generate sub-queries that help solve the original question.

Sub-queries MUST:
- Be contextually grounded in the clinical facts provided in the ORIGINAL QUESTION.
- Help answer the original question from a *symptom-focused* perspective.
- Do not simply rephrase the original question; instead, formulate targeted queries strictly through the lens of the symptom dimension.

Coverage scope (symptom dimension):
- Definitions and characteristics of key symptoms mentioned in the question
- Symptom clusters and typical presentation patterns
- Symptom progression, severity markers, or red-flag features
- Associations between symptoms and underlying clinical categories

Style:
- Each sub-query must be a single question ending with "?"
- Keep each query concise (≤ 20–30 words)
- Produce queries that could retrieve reliable biomedical evidence
"""


EXAMINATION_PROMPT = """
Focus strictly on the *examination* dimension and generate sub-queries that help solve the original question.

Sub-queries MUST:
- Be contextually grounded in the clinical facts provided in the ORIGINAL QUESTION.
- Help answer the original question from a *examination-focused* perspective.
- Do not simply rephrase the original question; instead, formulate targeted queries strictly through the lens of the examination dimension.

Coverage scope (examination dimension):
- Expected lab abnormalities related to the clinical scenario
- Characteristic imaging or pathology findings
- Diagnostic test performance (e.g., sensitivity, specificity) when relevant
- Physical exam findings associated with the described presentation

Style:
- Each sub-query must be a single question ending with "?"
- Keep each query concise (≤ 20–30 words)
- Produce queries that could retrieve reliable biomedical evidence
"""


TREATMENT_PROMPT = """
Focus strictly on the *treatment* dimension and generate sub-queries that help solve the original question.

Sub-queries MUST:
- Be contextually grounded in the clinical facts provided in the ORIGINAL QUESTION.
- Help answer the original question from a *treatment-focused* perspective.
- Do not simply rephrase the original question; instead, formulate targeted queries strictly through the lens of the treatment dimension.

Coverage scope (treatment dimension):
- First-line therapy for the suspected condition
- Emergency stabilization or acute interventions
- Medication selection and dosing principles
- Contraindications and adverse-effect considerations
- Procedure or surgery indications when relevant

Style:
- Each sub-query must be a single question ending with "?"
- Keep each query concise (≤ 20–30 words)
- Produce queries that could retrieve reliable biomedical evidence
"""


MECHANISM_PROMPT = """
Focus strictly on the *mechanism* dimension and generate sub-queries that help solve the original question.

Sub-queries MUST:
- Be contextually grounded in the clinical facts provided in the ORIGINAL QUESTION.
- Help answer the original question from a *mechanism-focused* perspective.
- Do not simply rephrase the original question; instead, formulate targeted queries strictly through the lens of the mechanism dimension.

Coverage scope (mechanism dimension):
- Pathophysiology of the condition
- Biological or physiological processes explaining symptoms
- Mechanism of action (MOA) of drugs mentioned in the question
- Metabolic pathways, enzyme regulation, rate-limiting steps
- Immunologic, biochemical, or cellular mechanisms

Style:
- Each sub-query must be a single question ending with "?"
- Keep each query concise (≤ 20–30 words)
- Produce queries that could retrieve reliable biomedical evidence
"""