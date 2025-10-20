import json
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from openai import OpenAI  # Assuming DeepSeek provides OpenAI-compatible API

@dataclass
class AgentResponse:
    """Standard response format for all agents"""
    success: bool
    data: Dict[str, Any]
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

class DeepSeekClient:
    """Unified DeepSeek API client"""
    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com/v1"):
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
    
    def generate_response(self, system_prompt: str, user_prompt: str, 
                         temperature: float = 0.3, max_tokens: int = 4000) -> str:
        """Generate response using DeepSeek model"""
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"API Error: {str(e)}"

class QuerySplitAgent:
    """Agent for splitting medical queries into multiple dimensions"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "QuerySplitAgent"
    
    def split_query(self, query: str) -> AgentResponse:
        """Split medical query into multiple dimensions"""
        
        system_prompt = """You are a medical query analysis specialist. Your task is to decompose complex medical queries into four key dimensions:

1. DISEASE: Related to disease diagnosis, etiology, pathophysiology, prognosis
2. SYMPTOM: Related to clinical manifestations, symptoms, signs, presentation
3. EXAMINATION: Related to diagnostic methods, lab tests, imaging studies, procedures  
4. TREATMENT: Related to therapeutic approaches, medications, surgeries, management

Generate 2-3 specific sub-queries for each dimension to ensure comprehensive coverage of the original query."""

        user_prompt = f"""
Analyze the following medical query and decompose it into four dimensions:

[ORIGINAL QUERY]
{query}

[OUTPUT REQUIREMENTS]
Provide output in strict JSON format only:

{{
    "original_query": "{query}",
    "sub_queries": {{
        "disease": ["sub-query 1", "sub-query 2", "sub-query 3"],
        "symptom": ["sub-query 1", "sub-query 2"],
        "examination": ["sub-query 1", "sub-query 2", "sub-query 3"],
        "treatment": ["sub-query 1", "sub-query 2"]
    }},
    "confidence_scores": {{
        "disease": 0.85,
        "symptom": 0.90,
        "examination": 0.75,
        "treatment": 0.80
    }}
}

Ensure each dimension has 2-3 specific, actionable sub-queries."""

        try:
            response = self.client.generate_response(system_prompt, user_prompt, 0.1)
            
            # Parse JSON response
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            json_str = response[start_idx:end_idx]
            parsed_data = json.loads(json_str)
            
            return AgentResponse(
                success=True,
                data=parsed_data,
                metadata={"agent": self.agent_name, "query": query}
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                data={},
                error=f"Query splitting failed: {str(e)}",
                metadata={"agent": self.agent_name, "query": query}
            )

class DiseaseAgent:
    """Specialized agent for disease-related queries"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "DiseaseAgent"
    
    def process(self, original_query: str, sub_query: str) -> AgentResponse:
        """Process disease-related sub-queries"""
        
        system_prompt = """You are a specialized Disease Diagnosis Expert with deep knowledge in:

- Disease identification and differential diagnosis
- Etiology and pathophysiology
- Risk factors and epidemiology
- Diagnostic criteria and classification
- Disease progression and prognosis
- Comorbidities and complications

Your analysis should be evidence-based, considering current medical guidelines and research."""

        user_prompt = f"""
[CONTEXT]
Original Query: {original_query}
Disease-specific Sub-query: {sub_query}

[ANALYSIS FRAMEWORK]
Please provide a comprehensive analysis following this structure:

1. DISEASE IDENTIFICATION
   - Primary disease entities to consider
   - Differential diagnosis list
   - Key distinguishing features

2. PATHOPHYSIOLOGICAL ANALYSIS
   - Underlying mechanisms
   - Risk factors and predispositions
   - Disease progression patterns

3. EVIDENCE-BASED ASSESSMENT
   - Supporting clinical evidence
   - Diagnostic confidence level
   - Ruling out alternatives

4. CLINICAL IMPLICATIONS
   - Prognostic considerations
   - Potential complications
   - Monitoring requirements

Provide your analysis in clear, structured format."""

        try:
            response = self.client.generate_response(system_prompt, user_prompt, 0.2)
            
            return AgentResponse(
                success=True,
                data={
                    "original_query": original_query,
                    "sub_query": sub_query,
                    "analysis": response,
                    "category": "disease",
                    "confidence": 0.85
                },
                metadata={"agent": self.agent_name, "processing_time": "timestamp"}
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                data={},
                error=f"Disease analysis failed: {str(e)}",
                metadata={"agent": self.agent_name, "sub_query": sub_query}
            )

class SymptomAgent:
    """Specialized agent for symptom-related queries"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "SymptomAgent"
    
    def process(self, original_query: str, sub_query: str) -> AgentResponse:
        """Process symptom-related sub-queries"""
        
        system_prompt = """You are a specialized Symptom Analysis Expert with expertise in:

- Symptom characterization and quantification
- Symptom patterns and temporal relationships
- Red flag identification
- Symptom clusters and syndromes
- Quality of life impact assessment
- Palliative and supportive approaches

Focus on detailed symptom analysis and clinical significance."""

        user_prompt = f"""
[CONTEXT]
Original Query: {original_query}
Symptom-specific Sub-query: {sub_query}

[ANALYSIS FRAMEWORK]
Please provide detailed symptom analysis:

1. SYMPTOM CHARACTERIZATION
   - Quality, severity, timing, and duration
   - Aggravating and relieving factors
   - Associated symptoms and patterns

2. CLINICAL SIGNIFICANCE
   - Red flags and urgent considerations
   - Common vs. uncommon presentations
   - Symptom clusters and syndromes

3. DIFFERENTIAL IMPLICATIONS
   - Top differential diagnoses suggested
   - Organ systems involved
   - Acute vs. chronic considerations

4. ASSESSMENT APPROACH
   - Key history elements to obtain
   - Physical examination findings
   - Symptom monitoring strategies

Provide specific, actionable insights."""

        try:
            response = self.client.generate_response(system_prompt, user_prompt, 0.3)
            
            return AgentResponse(
                success=True,
                data={
                    "original_query": original_query,
                    "sub_query": sub_query,
                    "analysis": response,
                    "category": "symptom",
                    "confidence": 0.90
                },
                metadata={"agent": self.agent_name}
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                data={},
                error=f"Symptom analysis failed: {str(e)}",
                metadata={"agent": self.agent_name, "sub_query": sub_query}
            )

class ExaminationAgent:
    """Specialized agent for examination and diagnostic queries"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "ExaminationAgent"
    
    def process(self, original_query: str, sub_query: str) -> AgentResponse:
        """Process examination-related sub-queries"""
        
        system_prompt = """You are a specialized Diagnostic Examination Expert with knowledge in:

- Laboratory tests and interpretations
- Imaging studies and findings
- Diagnostic procedures and protocols
- Test sensitivity and specificity
- Cost-effectiveness and guidelines
- Result interpretation and limitations

Provide evidence-based recommendations for diagnostic approaches."""

        user_prompt = f"""
[CONTEXT]
Original Query: {original_query}
Examination-specific Sub-query: {sub_query}

[ANALYSIS FRAMEWORK]
Please provide comprehensive diagnostic guidance:

1. DIAGNOSTIC STRATEGY
   - Recommended test sequence
   - First-line vs. specialized tests
   - Cost-benefit considerations

2. TEST CHARACTERISTICS
   - Sensitivity, specificity, accuracy
   - Positive/negative predictive values
   - Limitations and pitfalls

3. INTERPRETATION GUIDANCE
   - Normal vs. abnormal ranges
   - Clinical significance of findings
   - Follow-up testing indications

4. PRACTICAL CONSIDERATIONS
   - Test availability and accessibility
   - Patient preparation requirements
   - Result timing and urgency

Focus on clinically applicable recommendations."""

        try:
            response = self.client.generate_response(system_prompt, user_prompt, 0.25)
            
            return AgentResponse(
                success=True,
                data={
                    "original_query": original_query,
                    "sub_query": sub_query,
                    "analysis": response,
                    "category": "examination",
                    "confidence": 0.80
                },
                metadata={"agent": self.agent_name}
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                data={},
                error=f"Examination analysis failed: {str(e)}",
                metadata={"agent": self.agent_name, "sub_query": sub_query}
            )

class TreatmentAgent:
    """Specialized agent for treatment-related queries"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "TreatmentAgent"
    
    def process(self, original_query: str, sub_query: str) -> AgentResponse:
        """Process treatment-related sub-queries"""
        
        system_prompt = """You are a specialized Treatment and Management Expert with expertise in:

- Pharmacological therapies and regimens
- Non-pharmacological interventions
- Surgical and procedural options
- Treatment guidelines and protocols
- Side effect management
- Monitoring and follow-up strategies
- Patient education and shared decision-making

Base recommendations on current evidence and guidelines."""

        user_prompt = f"""
[CONTEXT]
Original Query: {original_query}
Treatment-specific Sub-query: {sub_query}

[ANALYSIS FRAMEWORK]
Please provide comprehensive treatment guidance:

1. THERAPEUTIC OPTIONS
   - First-line and alternative treatments
   - Mechanism of action and rationale
   - Evidence strength and guidelines

2. PRACTICAL IMPLEMENTATION
   - Dosing, administration, duration
   - Monitoring parameters and frequency
   - Titration and adjustment strategies

3. RISK-BENEFIT ANALYSIS
   - Efficacy and expected outcomes
   - Common and serious side effects
   - Contraindications and precautions

4. PATIENT-CENTERED CONSIDERATIONS
   - Shared decision-making factors
   - Cost and accessibility issues
   - Quality of life implications

Provide specific, actionable treatment recommendations."""

        try:
            response = self.client.generate_response(system_prompt, user_prompt, 0.2)
            
            return AgentResponse(
                success=True,
                data={
                    "original_query": original_query,
                    "sub_query": sub_query,
                    "analysis": response,
                    "category": "treatment",
                    "confidence": 0.85
                },
                metadata={"agent": self.agent_name}
            )
            
        except Exception as e:
            return AgentResponse(
                success=False,
                data={},
                error=f"Treatment analysis failed: {str(e)}",
                metadata={"agent": self.agent_name, "sub_query": sub_query}
            )

class MedicalQACoordinator:
    """Main coordinator for Medical QA Agents system"""
    
    def __init__(self, api_key: str):
        self.deepseek_client = DeepSeekClient(api_key)
        
        # Initialize all agents
        self.query_split_agent = QuerySplitAgent(self.deepseek_client)
        self.disease_agent = DiseaseAgent(self.deepseek_client)
        self.symptom_agent = SymptomAgent(self.deepseek_client)
        self.examination_agent = ExaminationAgent(self.deepseek_client)
        self.treatment_agent = TreatmentAgent(self.deepseek_client)
        
        self.agent_mapping = {
            "disease": self.disease_agent,
            "symptom": self.symptom_agent,
            "examination": self.examination_agent,
            "treatment": self.treatment_agent
        }
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process medical query through the multi-agent system"""
        
        print(f"🔍 Processing query: {query}")
        
        # Step 1: Query splitting
        print("📊 Step 1: Query splitting...")
        split_result = self.query_split_agent.split_query(query)
        
        if not split_result.success:
            return {
                "success": False,
                "error": split_result.error,
                "original_query": query
            }
        
        split_data = split_result.data
        print("✅ Query splitting completed")
        
        # Step 2: Process sub-queries with specialized agents
        print("🔄 Step 2: Processing sub-queries...")
        dimension_results = {}
        
        for dimension, sub_queries in split_data["sub_queries"].items():
            print(f"   Processing {dimension} dimension...")
            dimension_results[dimension] = []
            
            agent = self.agent_mapping.get(dimension)
            if not agent:
                print(f"   ⚠️ No agent found for dimension: {dimension}")
                continue
                
            for sub_query in sub_queries:
                result = agent.process(split_data["original_query"], sub_query)
                dimension_results[dimension].append({
                    "sub_query": sub_query,
                    "result": result
                })
        
        # Step 3: Generate comprehensive answer
        print("🎯 Step 3: Generating comprehensive answer...")
        final_answer = self._generate_comprehensive_answer(query, dimension_results)
        
        return {
            "success": True,
            "original_query": query,
            "query_analysis": split_data,
            "dimension_results": dimension_results,
            "comprehensive_answer": final_answer,
            "summary": self._generate_summary(dimension_results)
        }
    
    def _generate_comprehensive_answer(self, query: str, dimension_results: Dict) -> str:
        """Generate comprehensive answer by integrating all dimension analyses"""
        
        system_prompt = """You are a senior medical expert tasked with integrating multiple specialized analyses into a comprehensive, clinically actionable answer.

Synthesize information from disease, symptom, examination, and treatment perspectives to provide balanced, evidence-based recommendations."""

        # Build integrated analysis summary
        analysis_summary = "INTEGRATED ANALYSIS SUMMARY:\n\n"
        
        for dimension, results in dimension_results.items():
            analysis_summary += f"【{dimension.upper()} ANALYSIS】\n"
            for i, result in enumerate(results, 1):
                sub_query = result["sub_query"]
                agent_result = result["result"]
                
                if agent_result.success:
                    analysis_summary += f"{i}. {sub_query}\n"
                    # Extract key insights (first 200 chars as summary)
                    analysis_text = agent_result.data.get("analysis", "")
                    summary = analysis_text[:200] + "..." if len(analysis_text) > 200 else analysis_text
                    analysis_summary += f"   Key Insights: {summary}\n\n"
                else:
                    analysis_summary += f"{i}. {sub_query} - ANALYSIS FAILED: {agent_result.error}\n\n"
        
        user_prompt = f"""
[ORIGINAL QUERY]
{query}

[SPECIALIZED ANALYSES]
{analysis_summary}

[COMPREHENSIVE ANSWER REQUIREMENTS]
Please provide a integrated comprehensive answer that:

1. SYNTHESIZES key findings from all specialized analyses
2. PROVIDES evidence-based clinical recommendations
3. ADDRESSES uncertainties and knowledge gaps
4. OFFERS practical next steps
5. CONSIDERS risk-benefit tradeoffs

Structure your answer clearly for clinical utility."""

        return self.deepseek_client.generate_response(system_prompt, user_prompt, 0.2)
    
    def _generate_summary(self, dimension_results: Dict) -> Dict[str, Any]:
        """Generate summary statistics"""
        total_subqueries = 0
        successful_analyses = 0
        confidence_scores = []
        
        for dimension, results in dimension_results.items():
            for result in results:
                total_subqueries += 1
                if result["result"].success:
                    successful_analyses += 1
                    confidence = result["result"].data.get("confidence", 0.5)
                    confidence_scores.append(confidence)
        
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        
        return {
            "total_subqueries": total_subqueries,
            "successful_analyses": successful_analyses,
            "success_rate": successful_analyses / total_subqueries if total_subqueries > 0 else 0,
            "average_confidence": avg_confidence,
            "dimensions_covered": list(dimension_results.keys())
        }

# Usage Example and Demonstration
def demonstrate_system():
    """Demonstrate the Medical QA Agents system"""
    
    # Initialize system (replace with actual API key)
    api_key = "your_deepseek_api_key_here"
    medical_system = MedicalQACoordinator(api_key)
    
    # Test queries
    test_queries = [
        "A 55-year-old male presents with chest pain and shortness of breath. ECG shows ST elevation. What is the most likely diagnosis and recommended treatment?",
        "A 45-year-old female with type 2 diabetes presents with polyuria, polydipsia, and weight loss. What evaluations are needed and how should this be managed?",
        "Hypertensive patient develops dry cough after starting ACE inhibitor. What are the alternative treatment options?"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*80}")
        print(f"CASE {i}: {query}")
        print(f"{'='*80}")
        
        try:
            result = medical_system.process_query(query)
            
            if result["success"]:
                # Display query analysis
                print("\n📋 QUERY ANALYSIS:")
                for dimension, sub_queries in result["query_analysis"]["sub_queries"].items():
                    print(f"  🎯 {dimension.upper()}:")
                    for j, sq in enumerate(sub_queries, 1):
                        print(f"     {j}. {sq}")
                
                # Display summary statistics
                summary = result["summary"]
                print(f"\n📊 SUMMARY STATISTICS:")
                print(f"  Total Sub-queries: {summary['total_subqueries']}")
                print(f"  Successful Analyses: {summary['successful_analyses']}")
                print(f"  Success Rate: {summary['success_rate']:.1%}")
                print(f"  Average Confidence: {summary['average_confidence']:.1%}")
                
                # Display comprehensive answer
                print(f"\n💡 COMPREHENSIVE ANSWER:")
                print(result["comprehensive_answer"])
                
            else:
                print(f"❌ Processing failed: {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            print(f"❌ System error: {str(e)}")
        
        print(f"\n✅ Case {i} completed")
        print(f"{'='*80}")

if __name__ == "__main__":
    demonstrate_system()
