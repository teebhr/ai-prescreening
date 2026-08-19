import io
import time
import zipfile
import logging
import requests
from typing import Tuple
from pypdf import PdfReader
from core.config import settings

logger = logging.getLogger("pipeline.parser")


class PDFParserError(Exception):
    """Exception raised when PDF parsing fails."""
    pass


class PDFParser:
    """
    Stage 1: PDFParser Service.
    Parses PDF bytes into structured text/markdown.
    Logs inputs, processing method, and outputs for debugging.
    """

    def __init__(self, mineru_api_key: str = None, mineru_api_url: str = None):
        self.mineru_api_key = mineru_api_key or settings.mineru_api_key
        self.mineru_base_url = "https://mineru.net"

    def _is_api_key_valid(self) -> bool:
        """Check if MINERU_API_KEY is properly configured."""
        if not self.mineru_api_key:
            return False
        key_clean = str(self.mineru_api_key).strip().lower()
        if "your_" in key_clean or "here" in key_clean or len(key_clean) < 10 or key_clean == "none":
            return False
        return True

    def parse_pdf_bytes(self, pdf_bytes: bytes, filename: str = "resume.pdf") -> Tuple[str, str]:
        """
        Parses PDF bytes and extracts structured text/markdown content.

        Returns:
            Tuple[str, str]: (extracted_text, parsing_method_used)
        """
        start_time = time.time()
        byte_size = len(pdf_bytes) if pdf_bytes else 0

        logger.info("==================================================")
        logger.info(f"[Stage 1: Parser INPUT] Filename: '{filename}', Size: {byte_size} bytes")
        logger.info("==================================================")

        if not pdf_bytes or byte_size == 0:
            logger.error("[Stage 1: Parser ERROR] Empty PDF bytes received.")
            raise PDFParserError("Empty PDF file uploaded.")

        # Attempt extraction using MinerU v4 Cloud API if API key is valid
        if self._is_api_key_valid():
            logger.info("[Stage 1: Parser PROCESSING] Attempting extraction via MinerU v4 Cloud API...")
            try:
                extracted_text = self._extract_with_mineru_v4_api(pdf_bytes, filename)
                if extracted_text and len(extracted_text.strip()) > 0:
                    elapsed = round(time.time() - start_time, 3)
                    logger.info(f"[Stage 1: Parser OUTPUT] Method: MinerU v4 Cloud API, Length: {len(extracted_text)} chars, Latency: {elapsed}s")
                    logger.debug(f"[Stage 1: Parser OUTPUT SNIPPET]\n{extracted_text[:400]}...")
                    return extracted_text, "MinerU v4 Cloud API"
            except Exception as e:
                logger.warning(f"[Stage 1: Parser WARNING] MinerU v4 API failed: {str(e)}. Falling back to pypdf.")

        # Fallback to local pypdf extraction
        logger.info("[Stage 1: Parser PROCESSING] Attempting extraction via pypdf fallback...")
        try:
            extracted_text = self._extract_with_pypdf(pdf_bytes)
            if not extracted_text or len(extracted_text.strip()) == 0:
                logger.error("[Stage 1: Parser ERROR] pypdf extracted empty text.")
                raise PDFParserError("pypdf extracted empty text. PDF might be scanned or image-based.")

            elapsed = round(time.time() - start_time, 3)
            logger.info(f"[Stage 1: Parser OUTPUT] Method: pypdf (Fallback), Length: {len(extracted_text)} chars, Latency: {elapsed}s")
            logger.debug(f"[Stage 1: Parser OUTPUT SNIPPET]\n{extracted_text[:400]}...")
            return extracted_text, "pypdf (Fallback)"
        except Exception as e:
            logger.error(f"[Stage 1: Parser ERROR] Failed to parse PDF: {str(e)}")
            raise PDFParserError(f"Failed to parse PDF document: {str(e)}")

    def _extract_with_mineru_v4_api(self, pdf_bytes: bytes, filename: str) -> str:
        """Executes official 4-step MinerU v4 API extraction pipeline."""
        headers = {
            "Authorization": f"Bearer {self.mineru_api_key.strip()}",
            "Content-Type": "application/json"
        }

        # Step 1: Apply for upload URL batch
        batch_url = f"{self.mineru_base_url}/api/v4/file-urls/batch"
        payload = {
            "files": [{"name": filename, "data_id": "resume_1"}],
            "model_version": "vlm",
            "enable_formula": True,
            "enable_table": True
        }

        resp = requests.post(batch_url, headers=headers, json=payload, timeout=30)
        if resp.status_code != 200:
            raise Exception(f"MinerU batch URL request failed ({resp.status_code}): {resp.text}")

        res_data = resp.json()
        if res_data.get("code") != 0 or "data" not in res_data:
            raise Exception(f"MinerU batch URL returned error: {res_data.get('msg', 'Unknown error')}")

        batch_id = res_data["data"].get("batch_id")
        file_urls = res_data["data"].get("file_urls", [])

        if not batch_id or not file_urls:
            raise Exception(f"MinerU batch URL returned missing batch_id or file_urls: {res_data}")

        upload_url = file_urls[0]

        # Step 2: Upload file bytes to pre-signed URL via HTTP PUT
        upload_resp = requests.put(upload_url, data=pdf_bytes, timeout=60)
        if upload_resp.status_code not in (200, 201):
            raise Exception(f"MinerU S3/OSS file upload failed ({upload_resp.status_code}): {upload_resp.text}")

        # Step 3: Poll task status until done or failed
        poll_url = f"{self.mineru_base_url}/api/v4/extract/task/{batch_id}"
        poll_headers = {"Authorization": f"Bearer {self.mineru_api_key.strip()}"}

        max_attempts = 30
        poll_interval = 2.0
        full_zip_url = None

        for attempt in range(max_attempts):
            time.sleep(poll_interval)
            task_resp = requests.get(poll_url, headers=poll_headers, timeout=20)
            if task_resp.status_code == 200:
                task_data = task_resp.json()
                if task_data.get("code") == 0:
                    state = task_data.get("data", {}).get("state")
                    if state == "done":
                        full_zip_url = task_data.get("data", {}).get("full_zip_url")
                        break
                    elif state == "failed":
                        err_msg = task_data.get("data", {}).get("err_msg", "Extraction failed")
                        raise Exception(f"MinerU task failed: {err_msg}")

        if not full_zip_url:
            raise Exception("MinerU task timed out before completing.")

        # Step 4: Download result zip and extract full.md
        zip_resp = requests.get(full_zip_url, timeout=30)
        if zip_resp.status_code != 200:
            raise Exception(f"Failed to download MinerU result zip ({zip_resp.status_code})")

        zip_bytes = zip_resp.content
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
            for zip_filename in z.namelist():
                if zip_filename.endswith("full.md") or zip_filename == "full.md":
                    with z.open(zip_filename) as f:
                        return f.read().decode("utf-8")

        raise Exception("full.md not found in MinerU result zip archive.")

    def _extract_with_pypdf(self, pdf_bytes: bytes) -> str:
        """Extracts plain text using pypdf."""
        pdf_file = io.BytesIO(pdf_bytes)
        reader = PdfReader(pdf_file)
        text_parts = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        return "\n\n".join(text_parts)
