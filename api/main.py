import os
import time
import logging
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from core.config import settings
from core.schemas import ExtractedResumeProfile, ResumeEvaluationResult, JobDescriptionResponse
from core.job_descriptions import get_ai_data_intern_jd
from core.pdf_parser import PDFParser, PDFParserError
from core.extractor import ResumeExtractor, ResumeExtractorError
from core.evaluator import ResumeEvaluator, ResumeEvaluatorError

from api.dependencies import get_pdf_parser, get_resume_extractor, get_resume_evaluator

# Ensure logs directory exists
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(LOG_DIR, "app.log")

# Configure Root Logger to output to BOTH file ('logs/app.log') and console (stdout)
file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
console_handler = logging.StreamHandler()

log_formatter = logging.Formatter(
    fmt="%(asctime)s | %(name)-18s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
file_handler.setFormatter(log_formatter)
console_handler.setFormatter(log_formatter)

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)

# Avoid duplicate handlers if app is reloaded
if not root_logger.handlers:
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
else:
    root_logger.handlers = [file_handler, console_handler]

logger = logging.getLogger("api.main")
logger.info(f"Logging initialized. Log file path: '{LOG_FILE_PATH}'")

# Initialize FastAPI application
app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description=settings.app_description,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
async def health_check(
    parser: PDFParser = Depends(get_pdf_parser),
    extractor: ResumeExtractor = Depends(get_resume_extractor),
    evaluator: ResumeEvaluator = Depends(get_resume_evaluator)
):
    """
    Health check endpoint returning system status and API configuration info.
    """
    logger.info("[API Request] GET /health")
    return {
        "status": "healthy",
        "pipeline": "Parser -> Extractor -> Evaluator",
        "model": settings.gemma_model_name,
        "google_api_configured": extractor._is_api_key_valid(),
        "mineru_api_configured": parser._is_api_key_valid(),
        "log_file": LOG_FILE_PATH
    }


@app.get("/jd/ai-data-intern", response_model=JobDescriptionResponse, tags=["Job Descriptions"])
async def get_ai_data_intern_jd_endpoint():
    """
    Returns the official Job Description criteria for AI & Data Solution Intern.
    """
    logger.info("[API Request] GET /jd/ai-data-intern")
    return get_ai_data_intern_jd()


@app.post("/extract-resume", response_model=ExtractedResumeProfile, tags=["Resume Processing"])
async def extract_resume(
    file: UploadFile = File(...),
    parser: PDFParser = Depends(get_pdf_parser),
    extractor: ResumeExtractor = Depends(get_resume_extractor)
):
    """
    Stage 1 + Stage 2 Endpoint:
    Parses PDF resume and extracts the 4 scoring-relevant fields:
    education, project, domain_knowledge, tools.
    """
    t_start = time.time()
    logger.info(f"========== [API Request: POST /extract-resume] Filename: '{file.filename}', ContentType: '{file.content_type}' ==========")

    if not file.filename.lower().endswith(".pdf"):
        logger.error(f"[API Error] Invalid file extension: '{file.filename}'")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files (.pdf) are supported."
        )

    try:
        contents = await file.read()
        logger.info(f"[API Input] Read {len(contents)} bytes from uploaded file.")

        # Stage 1: Parse PDF
        t1 = time.time()
        raw_text, method_used = parser.parse_pdf_bytes(contents, filename=file.filename)
        stage1_time = round(time.time() - t1, 3)

        # Stage 2: Extract Fields via LLM
        t2 = time.time()
        profile = extractor.extract(raw_text)
        stage2_time = round(time.time() - t2, 3)

        total_time = round(time.time() - t_start, 3)
        logger.info(f"[API Success] POST /extract-resume completed in {total_time}s (Stage 1 Parser: {stage1_time}s, Stage 2 Extractor: {stage2_time}s)")
        return profile

    except PDFParserError as e:
        logger.error(f"[API Error] Stage 1 Parser failed: {str(e)}")
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except ResumeExtractorError as e:
        logger.error(f"[API Error] Stage 2 Extractor failed: {str(e)}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
    except Exception as e:
        logger.error(f"[API Error] Unexpected failure: {str(e)}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Unexpected error: {str(e)}")


@app.post("/evaluate-resume", response_model=ResumeEvaluationResult, tags=["Resume Processing"])
async def evaluate_resume(
    file: UploadFile = File(...),
    custom_jd: Optional[str] = None,
    parser: PDFParser = Depends(get_pdf_parser),
    extractor: ResumeExtractor = Depends(get_resume_extractor),
    evaluator: ResumeEvaluator = Depends(get_resume_evaluator)
):
    """
    Full 3-Stage Pipeline Endpoint:
    Parser (PDF) -> Extractor (LLM 4 fields) -> Evaluator (LLM Rubric Evaluation).
    Returns complete structured evaluation score and category details.
    """
    t_start = time.time()
    logger.info(f"========== [API Request: POST /evaluate-resume] Filename: '{file.filename}', ContentType: '{file.content_type}' ==========")

    if not file.filename.lower().endswith(".pdf"):
        logger.error(f"[API Error] Invalid file extension: '{file.filename}'")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files (.pdf) are supported."
        )

    try:
        contents = await file.read()
        logger.info(f"[API Input] Read {len(contents)} bytes from uploaded file.")

        # Stage 1: Parse PDF
        t1 = time.time()
        raw_text, method_used = parser.parse_pdf_bytes(contents, filename=file.filename)
        stage1_time = round(time.time() - t1, 3)

        # Stage 2: Extract 4 fields
        t2 = time.time()
        profile = extractor.extract(raw_text)
        stage2_time = round(time.time() - t2, 3)

        # Stage 3: Evaluate against Rubric
        t3 = time.time()
        result = evaluator.evaluate(profile, custom_jd=custom_jd)
        stage3_time = round(time.time() - t3, 3)

        total_time = round(time.time() - t_start, 3)
        logger.info("==================================================")
        logger.info(f"[API SUCCESS] Overall Score: {result.overall_score}/100")
        logger.info(f"[API TIMING METRICS] Total Latency: {total_time}s | Stage 1 (Parser): {stage1_time}s | Stage 2 (Extractor): {stage2_time}s | Stage 3 (Evaluator): {stage3_time}s")
        logger.info("==================================================")

        return result

    except PDFParserError as e:
        logger.error(f"[API Error] Stage 1 Parser failed: {str(e)}")
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except ResumeExtractorError as e:
        logger.error(f"[API Error] Stage 2 Extractor failed: {str(e)}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
    except ResumeEvaluatorError as e:
        logger.error(f"[API Error] Stage 3 Evaluator failed: {str(e)}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
    except Exception as e:
        logger.error(f"[API Error] Unexpected failure: {str(e)}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Unexpected error: {str(e)}")
