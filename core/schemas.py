from typing import List, Optional
from pydantic import BaseModel, Field


# ==========================================
# STAGE 2: EXTRACTOR SCHEMAS (Anonymized)
# ==========================================

class ExtractedResumeProfile(BaseModel):
    """
    Schema for Stage 2 LLM Extractor output.
    Contains ONLY the 4 scoring-relevant fields for anonymized screening:
    - education
    - project
    - domain_knowledge
    - tools
    """
    education: List[str] = Field(
        default_factory=list,
        description="List of candidate's degrees, STEM background, institutions, and computing/data coursework."
    )
    project: List[str] = Field(
        default_factory=list,
        description="List of candidate's software/AI projects, work experience, internships, and applications built."
    )
    domain_knowledge: List[str] = Field(
        default_factory=list,
        description="List of domain knowledge and concepts (e.g. Natural Language Processing, Machine Learning, LLMs, RAG, Automation)."
    )
    tools: List[str] = Field(
        default_factory=list,
        description="List of programming languages, tools, frameworks, and infrastructure (e.g. Python, Prompt Engineering, Context Engineering, REST API, JSON, n8n, SQL, Docker, AWS)."
    )


# ==========================================
# STAGE 3: EVALUATOR SCHEMAS (Anonymized)
# ==========================================

class CategoryEvaluation(BaseModel):
    """
    Schema for evaluation breakdown per scoring category.
    """
    score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Numerical score from 0 to 100 based on the rubric."
    )
    reasoning: str = Field(
        ...,
        description="Detailed justification in clear English explaining why this score was assigned according to the rubric."
    )
    key_highlights: List[str] = Field(
        default_factory=list,
        description="Bullet list of candidate strengths matching Job Description criteria."
    )
    missing_requirements: List[str] = Field(
        default_factory=list,
        description="Bullet list of gaps or missing qualifications relative to Job Description requirements."
    )


class ResumeEvaluationResult(BaseModel):
    """
    Schema for Stage 3 LLM Evaluator output.
    Anonymized evaluation result against the official Job Description and concrete 0-100 rubric.
    """
    target_position: str = Field(
        ...,
        description="Position title evaluated against (e.g. AI & Data Solution Intern)."
    )
    overall_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Weighted overall score: (0.20 * education) + (0.30 * project) + (0.25 * knowledge) + (0.25 * tools)."
    )
    overall_reasoning: str = Field(
        ...,
        description="Executive summary in clear English justifying candidate fit."
    )

    # 4 Category Evaluations matching 4 Extracted Fields
    education_and_experience: CategoryEvaluation = Field(
        ...,
        description="Evaluation of academic background and education criteria (20% weight)."
    )
    skills: CategoryEvaluation = Field(
        ...,
        description="Evaluation of project experience and software engineering skills (30% weight)."
    )
    knowledge: CategoryEvaluation = Field(
        ...,
        description="Evaluation of domain knowledge in NLP, ML, LLMs, and Automation (25% weight)."
    )
    tools: CategoryEvaluation = Field(
        ...,
        description="Evaluation of tools, Python proficiency, prompt engineering, and infrastructure (25% weight)."
    )


# ==========================================
# JOB DESCRIPTION SCHEMAS
# ==========================================

class Tools(BaseModel):
    """
    Schema for the tools section of the job description.
    """
    programming_languages: List[str]
    foundation: List[str]
    infrastructure: List[str]
    automation: List[str]
    cloud_platforms: List[str]


class Requirements(BaseModel):
    """
    Schema for the requirements section of the job description.
    """
    education_and_experience: List[str]
    skills: List[str]
    knowledge: List[str]
    tools: Tools


class JobDescriptionResponse(BaseModel):
    """
    Schema for returning Job Description reference details.
    """
    position_title: str
    qualifications: List[str]
    responsibilities: List[str]
    requirements: Requirements
