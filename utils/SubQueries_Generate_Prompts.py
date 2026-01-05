# /utils/SubQueries_Generate_Prompts.py

# ==============================================================================
# 1. Disease Dimension
# ==============================================================================
DISEASE_PROMPT = """
**GOAL**: Generate search queries to confirm a diagnosis, identify the disease based on clues, or distinguish between similar conditions.

**FOCUS AREAS**:
- **Diagnostic Criteria**: Gold standard tests or criteria (e.g., DSM-5, Duke criteria).
- **Differential Diagnosis**: Key features that rule IN one option and rule OUT others.
- **Etiology**: The specific cause (viral, bacterial, autoimmune, genetic) of the condition.
- **Risk Factors**: Patient demographics or history that strongly suggest a specific disease.

**EXAMPLES**:
- Gold standard diagnostic criteria for [Option X]
- Key distinguishing clinical features between [Option A] and [Option B]
- Most common etiology of [Patient's Presentation] in [Patient's Age Group]
- Is [Risk Factor from Question] a strong predictor for [Option X]?
"""

# ==============================================================================
# 2. Symptom Dimension
# ==============================================================================
SYMPTOM_PROMPT = """
**GOAL**: Generate search queries to link specific clinical signs/symptoms to the correct medical condition.

**FOCUS AREAS**:
- **Pathognomonic Signs**: Symptoms that are highly specific to a single disease.
- **Typical vs. Atypical Presentation**: Does the patient's presentation match the textbook description of the option?
- **Symptom Clusters**: Do the concurrent symptoms (Syndrome) point to a specific option?
- **Complications**: Is the symptom a known complication of [Option X]?

**EXAMPLES**:
- Is [Specific Symptom] a pathognomonic sign of [Option X]?
- Typical clinical presentation triad of [Option X]
- Differential diagnosis for patient presenting with [Symptom A] and [Symptom B]
- Can [Option X] cause [Specific Symptom described in question]?
"""

# ==============================================================================
# 3. Examination Dimension
# ==============================================================================
EXAMINATION_PROMPT = """
**GOAL**: Generate search queries to interpret specific diagnostic findings (Labs, Imaging, Biopsy).

**FOCUS AREAS**:
- **Interpretation**: What does an elevated/decreased level of X indicate?
- **Imaging Signatures**: Specific signs on CT/MRI/X-ray (e.g., "Ground-glass opacity").
- **Histopathology**: Key biopsy findings that confirm a diagnosis.
- **Physical Exam Signs**: Significance of specific maneuvers (e.g., Murphy's sign).

**EXAMPLES**:
- Clinical significance of elevated [Lab Value] in the context of [Symptom]
- Characteristic CT imaging findings of [Option X]
- Histopathological features distinguishing [Option A] from [Option B]
- What does a positive [Physical Exam Sign] indicate?
"""

# ==============================================================================
# 4. Treatment Dimension
# ==============================================================================
TREATMENT_PROMPT = """
**GOAL**: Generate search queries to verify clinical management steps, drug choices, and standard protocols.

**FOCUS AREAS**:
- **Clinical Guidelines**: First-line, Second-line, and Gold Standard treatments.
- **Maintenance & Duration**: Long-term management protocols (Start, Stop, or Continue?).
- **Contraindications**: When strictly NOT to use a drug.
- **Adverse Effects vs. Interactions**: Distinguishing side effects from drug-drug interactions.

**EXAMPLES**:
- Current clinical guidelines for the treatment of [Disease X]
- Is long-term maintenance therapy with [Medication A] recommended for [Condition B]?
- Contraindications for prescribing [Medication A] in patients with [Comorbidity C]
- Management of [Medication A] induced toxicity
- First-line antibiotic of choice for [Infection Y]
"""

# ==============================================================================
# 5. Mechanism Dimension
# ==============================================================================
MECHANISM_PROMPT = """
**GOAL**: Generate search queries to explain the biological, physiological, or pharmacological basis of the scenario.

**FOCUS AREAS**:
- **Mechanism of Action (MOA)**: How a drug works at the receptor/molecular level.
- **Pathophysiology**: The biological process causing the symptoms.
- **Metabolism & Pharmacokinetics**: CYP interactions, excretion pathways.
- **Genetic/Molecular Basis**: Underlying mutations or pathways.

**EXAMPLES**:
- Mechanism of action of [Medication X] on [Target Receptor]
- Pathophysiological mechanism causing [Symptom] in [Disease X]
- Interaction mechanism between [Drug A] and [Drug B]
- Physiological basis for [Clinical Finding] in [Disease Y]
"""
