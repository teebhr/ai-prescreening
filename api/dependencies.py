from core.pdf_parser import PDFParser
from core.extractor import ResumeExtractor
from core.evaluator import ResumeEvaluator


def get_pdf_parser() -> PDFParser:
    """Dependency provider for PDFParser instance (Stage 1: Parser)."""
    return PDFParser()


def get_extractor() -> ResumeExtractor:
    """Dependency provider for ResumeExtractor instance (Stage 2: Extractor)."""
    return ResumeExtractor()


def get_evaluator() -> ResumeEvaluator:
    """Dependency provider for ResumeEvaluator instance (Stage 3: Evaluator)."""
    return ResumeEvaluator()


# Aliases for api.main compatibility
get_resume_extractor = get_extractor
get_resume_evaluator = get_evaluator
