import time
import json
import logging
from typing import Optional, Union
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import settings
from core.schemas import ResumeEvaluationResult, ExtractedResumeProfile
from core.job_descriptions import get_formatted_jd

logger = logging.getLogger("pipeline.evaluator")


# Concrete Rubric definition for documentation and prompt reference in English
SCORING_RUBRIC = """
=== CONCRETE SCORING RUBRIC (0 - 100 SCALE) ===

1. Education & Experience (Education) [Weight: 20%]
   - 90-100: Studying or graduated in Computer Science, Data Science, AI, Computer Engineering, Statistics, or STEM field + clear interest in AI, Automation, or Data-driven solutions.
   - 70-89: STEM or technical degree with computing/data coursework.
   - 50-69: Non-STEM background with demonstrated self-study/certifications in programming or AI.
   - 0-49: Unrelated background with no computing or STEM coursework.

2. Projects & Experience (Project) [Weight: 30%]
   - 90-100: Hands-on experience developing AI applications, LLMs, prompt tuning, API/JSON automation pipelines, or software integration.
   - 70-89: Hands-on experience in software engineering, data analysis, or basic Machine Learning projects.
   - 50-69: Minor academic coding exercises or basic scripts without AI/automation focus.
   - 0-49: No software, data, or AI project experience demonstrated.

3. Domain Knowledge (Domain Knowledge) [Weight: 25%]
   - 90-100: Clear understanding of Natural Language Processing (NLP), Machine Learning concepts, LLMs, RAG, and Automation workflows.
   - 70-89: Good grasp of basic Machine Learning algorithms and general AI principles.
   - 50-69: Basic computer science awareness without NLP/ML depth.
   - 0-49: Lacks understanding of NLP, ML, or AI concepts.

4. Tools & Technical Proficiency (Tools) [Weight: 25%]
   - 90-100: Proficient in Python, Prompt Engineering, Context Engineering, REST API, JSON + bonus tools (n8n, SQL, Docker, or Cloud Platforms).
   - 70-89: Proficient in Python, REST API, JSON, and basic prompt engineering without bonus tools.
   - 50-69: Basic Python scripting or general tools without prompt/context engineering.
   - 0-49: No Python or relevant tool proficiency.
"""


class ResumeEvaluatorError(Exception):
    """Exception raised during LLM evaluation."""
    pass


class ResumeEvaluator:
    """
    Stage 3 Service: Evaluator (LLM).
    Evaluates candidate's 4 extracted fields (education, project, domain_knowledge, tools)
    against the official Job Description using the concrete scoring rubric in an anonymized manner.

    Uses Pydantic structured output (.with_structured_output).
    """

    def __init__(self, google_api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.google_api_key = google_api_key if google_api_key is not None else settings.google_api_key
        self.model_name = model_name or settings.gemma_model_name
        self.prompt_template = self._create_prompt_template()

    def _create_prompt_template(self) -> PromptTemplate:
        template = """You are an expert HR AI Recruiter and AI Engineering Lead evaluating anonymized candidate profiles.
Evaluate the candidate's extracted profile against the official Job Description for position: {position_title}.

{scoring_rubric}

Evaluate the candidate across the 4 extracted fields:
1. `education_and_experience`: Evaluated against `education` field.
2. `skills`: Evaluated against `project` field (practical project & software engineering experience).
3. `knowledge`: Evaluated against `domain_knowledge` field (NLP, ML, LLMs, Automation).
4. `tools`: Evaluated against `tools` field (Python, Prompt/Context Engineering, API, JSON, n8n, SQL, Docker, Cloud).

For each category, strictly apply the rubric to assign:
- `score`: Numerical score (0-100).
- `reasoning`: Detailed justification and reasoning in clear English explaining why the score was assigned based on the rubric criteria.
- `key_highlights`: Bullet list of matching strengths found in candidate profile.
- `missing_requirements`: Bullet list of gaps relative to JD requirements.

Also provide:
- `target_position`: "{position_title}"
- `overall_score`: Weighted overall score = (0.20 * education) + (0.30 * project/skills) + (0.25 * knowledge) + (0.25 * tools).
- `overall_reasoning`: Executive summary of candidate fit in clear English.

=== OFFICIAL JOB DESCRIPTION ===
{job_description}

=== CANDIDATE EXTRACTED FIELDS ===
{candidate_profile}
"""
        return PromptTemplate(
            template=template,
            input_variables=["position_title", "job_description", "candidate_profile"],
            partial_variables={
                "scoring_rubric": SCORING_RUBRIC
            }
        )

    def _is_api_key_valid(self) -> bool:
        """Check if GOOGLE_API_KEY is properly configured."""
        if not self.google_api_key:
            return False
        key_clean = str(self.google_api_key).strip().lower()
        if "your_" in key_clean or "here" in key_clean or len(key_clean) < 10 or key_clean == "none":
            return False
        return True

    def _format_profile_for_prompt(self, profile: Union[ExtractedResumeProfile, str]) -> str:
        """Format candidate 4 scoring fields into clear context for prompt."""
        if isinstance(profile, str):
            return profile

        edu_str = "\n".join(f"   - {item}" for item in profile.education) if profile.education else "   - N/A"
        proj_str = "\n".join(f"   - {item}" for item in profile.project) if profile.project else "   - N/A"
        know_str = "\n".join(f"   - {item}" for item in profile.domain_knowledge) if profile.domain_knowledge else "   - N/A"
        tools_str = "\n".join(f"   - {item}" for item in profile.tools) if profile.tools else "   - N/A"

        formatted = f"""1. Education:
{edu_str}

2. Projects & Experience:
{proj_str}

3. Domain Knowledge:
{know_str}

4. Tools & Technical Skills:
{tools_str}
"""
        return formatted

    def evaluate(self, profile: Union[ExtractedResumeProfile, str], custom_jd: Optional[str] = None) -> ResumeEvaluationResult:
        """
        Runs LLM evaluation on 4 extracted candidate fields using concrete rubric.
        Uses Pydantic structured output (.with_structured_output).
        Raises ResumeEvaluatorError if GOOGLE_API_KEY is unconfigured or evaluation fails.
        """
        start_time = time.time()
        formatted_jd = get_formatted_jd(custom_jd)
        formatted_profile = self._format_profile_for_prompt(profile)
        position_title = "AI & Data Solution Intern"

        logger.info("==================================================")
        logger.info(f"[Stage 3: Evaluator INPUT] Candidate Profile for Position: '{position_title}'")
        logger.info("==================================================")
        logger.debug(f"[Stage 3: Evaluator INPUT CONTEXT]\n{formatted_profile}")

        if not self._is_api_key_valid():
            logger.error("[Stage 3: Evaluator ERROR] Invalid or missing GOOGLE_API_KEY.")
            raise ResumeEvaluatorError(
                "GOOGLE_API_KEY is not configured or valid. "
                "Please configure a valid GOOGLE_API_KEY in your .env file."
            )

        try:
            logger.info(f"[Stage 3: Evaluator PROCESSING] Invoking Model '{self.model_name}' to score candidate against rubric...")
            llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self.google_api_key,
                temperature=settings.llm_temperature,
                max_retries=0
            )

            # Bind Pydantic model for structured output
            structured_llm = llm.with_structured_output(ResumeEvaluationResult)
            chain = self.prompt_template | structured_llm

            result: ResumeEvaluationResult = chain.invoke({
                "position_title": position_title,
                "job_description": formatted_jd,
                "candidate_profile": formatted_profile
            })

            elapsed = round(time.time() - start_time, 3)

            logger.info("==================================================")
            logger.info(f"[Stage 3: Evaluator OUTPUT] Overall Score: {result.overall_score}/100, Latency: {elapsed}s")
            logger.info(f"    - Education Score (20%): {result.education_and_experience.score}")
            logger.info(f"    - Project/Skills Score (30%): {result.skills.score}")
            logger.info(f"    - Domain Knowledge Score (25%): {result.knowledge.score}")
            logger.info(f"    - Tools Score (25%): {result.tools.score}")
            logger.info(f"    - Overall Rationale: {result.overall_reasoning}")
            logger.info("==================================================")
            logger.debug(f"[Stage 3: Evaluator FULL JSON OUTPUT]\n{result.model_dump_json(indent=2)}")

            return result

        except Exception as e:
            logger.error(f"[Stage 3: Evaluator ERROR] LLM evaluation failed: {str(e)}")
            raise ResumeEvaluatorError(f"LLM Evaluation failed: {str(e)}")
