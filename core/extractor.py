import time
import json
import logging
from typing import Optional
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import settings
from core.schemas import ExtractedResumeProfile

logger = logging.getLogger("pipeline.extractor")


class ResumeExtractorError(Exception):
    """Exception raised during LLM information extraction."""
    pass


class ResumeExtractor:
    """
    Stage 2 Service: Extractor (LLM).
    Extracts ONLY the 4 scoring-relevant fields from raw resume text for anonymized evaluation:
    1. education
    2. project
    3. domain_knowledge
    4. tools

    Uses Pydantic structured output (.with_structured_output).
    """

    def __init__(self, google_api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.google_api_key = google_api_key if google_api_key is not None else settings.google_api_key
        self.model_name = model_name or settings.gemma_model_name
        self.prompt_template = self._create_prompt_template()

    def _create_prompt_template(self) -> PromptTemplate:
        template = """You are an expert AI Resume Data Parser focused on extracting anonymized candidate information for screening.
Your task is to analyze the unstructured raw text extracted from a candidate's resume PDF and extract ONLY the 4 key fields required for candidate scoring:

1. `education`: List of academic background, degrees, field of study (e.g. Computer Science, Data Science, AI), and educational institutions.
2. `project`: List of work experience, internships, academic projects, personal projects, and software/AI applications developed.
3. `domain_knowledge`: List of domain knowledge and theoretical/practical concepts (e.g. Natural Language Processing - NLP, Machine Learning, LLMs, RAG, Automation).
4. `tools`: List of programming languages, tools, frameworks, and technologies (e.g. Python, Prompt Engineering, Context Engineering, REST API, JSON, n8n, SQL, Docker, Cloud Platforms).

Do NOT extract candidate name, email, phone, address, or identification.

=== RAW RESUME TEXT ===
{resume_text}
"""
        return PromptTemplate(
            template=template,
            input_variables=["resume_text"]
        )

    def _is_api_key_valid(self) -> bool:
        """Check if GOOGLE_API_KEY is properly configured."""
        if not self.google_api_key:
            return False
        key_clean = str(self.google_api_key).strip().lower()
        if "your_" in key_clean or "here" in key_clean or len(key_clean) < 10 or key_clean == "none":
            return False
        return True

    def extract(self, resume_text: str) -> ExtractedResumeProfile:
        """
        Extracts scoring-relevant fields into structured Pydantic ExtractedResumeProfile via Gemma / Gemini.
        Raises ResumeExtractorError if GOOGLE_API_KEY is unconfigured or extraction fails.
        """
        start_time = time.time()
        text_len = len(resume_text) if resume_text else 0

        logger.info("==================================================")
        logger.info(f"[Stage 2: Extractor INPUT] Input Raw Text Length: {text_len} characters")
        logger.info("==================================================")
        logger.debug(f"[Stage 2: Extractor INPUT SNIPPET]\n{resume_text[:300] if resume_text else ''}...")

        if not resume_text or not resume_text.strip():
            logger.error("[Stage 2: Extractor ERROR] Empty resume text provided.")
            raise ResumeExtractorError("Cannot extract from empty resume text.")

        if not self._is_api_key_valid():
            logger.error("[Stage 2: Extractor ERROR] Invalid or missing GOOGLE_API_KEY.")
            raise ResumeExtractorError(
                "GOOGLE_API_KEY is not configured or valid. "
                "Please configure a valid GOOGLE_API_KEY in your .env file."
            )

        try:
            logger.info(f"[Stage 2: Extractor PROCESSING] Invoking Model '{self.model_name}' via LangChain with Pydantic structured output...")
            llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self.google_api_key,
                temperature=settings.llm_temperature,
                max_retries=0
            )

            # Bind Pydantic model for structured output
            structured_llm = llm.with_structured_output(ExtractedResumeProfile)
            chain = self.prompt_template | structured_llm

            result: ExtractedResumeProfile = chain.invoke({"resume_text": resume_text})
            elapsed = round(time.time() - start_time, 3)

            logger.info(f"[Stage 2: Extractor OUTPUT] Anonymized Extraction Completed, Latency: {elapsed}s")
            logger.info(f"    - Education ({len(result.education)} items): {result.education}")
            logger.info(f"    - Projects ({len(result.project)} items): {result.project}")
            logger.info(f"    - Domain Knowledge ({len(result.domain_knowledge)} items): {result.domain_knowledge}")
            logger.info(f"    - Tools ({len(result.tools)} items): {result.tools}")
            logger.debug(f"[Stage 2: Extractor FULL JSON OUTPUT]\n{result.model_dump_json(indent=2)}")

            return result

        except Exception as e:
            logger.error(f"[Stage 2: Extractor ERROR] LLM extraction failed: {str(e)}")
            raise ResumeExtractorError(f"LLM Extraction failed: {str(e)}")
