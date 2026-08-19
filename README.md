# AI Resume Screening API System

An automated, 3-stage anonymized resume parsing and scoring system built with **FastAPI**, **LangChain**, **Gemma / Gemini (via Google AI Studio)**, and **MinerU Cloud API**.

Designed specifically to evaluate candidates for the **AI & Data Solution Intern** position using a concrete 0–100 scoring rubric.

---

## 🏗 Architecture & Pipeline Design

```
                     ┌───────────────────────────┐
                     │    User / API Request     │
                     └─────────────┬─────────────┘
                                   │  Upload PDF Resume
                                   ▼
 ┌──────────────────────────────────────────────────────────────────┐
 │  STAGE 1: Parser (PDFParser)                                     │
 │  - Primary: MinerU v4 Cloud API (POST /api/v4/file-urls/batch)   │
 │  - Fallback: Local pypdf engine                                  │
 └─────────────────────────────────┬────────────────────────────────┘
                                   │  Raw Resume Text / Markdown
                                   ▼
 ┌──────────────────────────────────────────────────────────────────┐
 │  STAGE 2: Extractor (ResumeExtractor)                            │
 │  - Gemma / Gemini via LangChain ChatGoogleGenerativeAI           │
 │  - Native Pydantic structured output (.with_structured_output)   │
 │  - Extracts 4 scoring fields (Anonymized: NO candidate_name):    │
 │    1. education  2. project  3. domain_knowledge  4. tools       │
 └─────────────────────────────────┬────────────────────────────────┘
                                   │  Anonymized ExtractedResumeProfile
                                   ▼
 ┌──────────────────────────────────────────────────────────────────┐
 │  STAGE 3: Evaluator (ResumeEvaluator)                            │
 │  - Gemma / Gemini via LangChain ChatGoogleGenerativeAI           │
 │  - Evaluates extracted fields against Official JD & Rubric       │
 │  - Computes weighted overall score:                              │
 │    • Education (20%)   • Projects / Practical Skills (30%)     │
 │    • Domain Knowledge (25%)   • Tools & Infrastructure (25%)     │
 └─────────────────────────────────┬────────────────────────────────┘
                                   │  Anonymized ResumeEvaluationResult
                                   ▼
                     ┌───────────────────────────┐
                     │    JSON Response Output   │
                     └───────────────────────────┘
```
---

## 📐 Concrete 0–100 Rubric Breakdown

For score calibration, we guide the LLM with the criteria below:

1. **Education & Experience (Education) [Weight: 20%]**
   - **90–100**: Computer Science, Data Science, AI, Computer Engineering, Statistics, or STEM degree + interest in AI/Automation.
   - **70–89**: STEM or technical degree with computing/data coursework.
   - **50–69**: Non-STEM background with self-study/certifications in programming or AI.
   - **0–49**: Unrelated background without computing or STEM coursework.

2. **Projects & Experience (Project) [Weight: 30%]**
   - **90–100**: Direct experience building AI applications, LLMs, prompt tuning, API/JSON automation pipelines, or software integration.
   - **70–89**: Software engineering, data analysis, or basic Machine Learning projects.
   - **50–69**: Minor coding exercises or basic scripts without AI/automation focus.
   - **0–49**: No software, data, or AI project experience.

3. **Domain Knowledge (Domain Knowledge) [Weight: 25%]**
   - **90–100**: Clear grasp of Natural Language Processing (NLP), Machine Learning, LLMs, RAG, and Automation workflows.
   - **70–89**: Good understanding of basic Machine Learning algorithms and general AI concepts.
   - **50–69**: Basic computer science awareness without NLP/ML depth.
   - **0–49**: Lacks understanding of NLP, ML, or AI concepts.

4. **Tools & Technical Skills (Tools) [Weight: 25%]**
   - **90–100**: Proficient in Python, Prompt Engineering, Context Engineering, REST API, JSON + bonus tools (n8n, SQL, Docker, AWS/GCP/Azure).
   - **70–89**: Proficient in Python, REST API, JSON, and basic prompt engineering.
   - **50–69**: Basic Python scripting or general tools without prompt/context engineering.
   - **0–49**: No Python or relevant tool proficiency.

---

## 📋 JSON Response Schema (`ResumeEvaluationResult`)

```json
{
  "target_position": "AI & Data Solution Intern",
  "overall_score": 100.0,
  "overall_reasoning": "Executive summary of candidate fit...",
  "education_and_experience": {
    "score": 100.0,
    "reasoning": "Rubric justification...",
    "key_highlights": ["Degree in CS", "AI/ML Coursework"],
    "missing_requirements": []
  },
  "skills": {
    "score": 100.0,
    "reasoning": "Rubric justification...",
    "key_highlights": ["Built AI Resume API", "Automated n8n Data Pipelines"],
    "missing_requirements": []
  },
  "knowledge": {
    "score": 100.0,
    "reasoning": "Rubric justification...",
    "key_highlights": ["LLMs & RAG Architecture", "Prompt & Context Engineering"],
    "missing_requirements": []
  },
  "tools": {
    "score": 100.0,
    "reasoning": "Rubric justification...",
    "key_highlights": ["Python, REST API, JSON", "n8n, Docker, SQL, AWS"],
    "missing_requirements": []
  }
}
```

---

## 📂 Project Structure

```
ai-pre-screening/
├── .env.example              # Environment variables template
├── requirements.txt          # Python package dependencies
├── architecture_diagram.drawio # Draw.io Architecture Diagram
├── logs/                     # Application log directory
│   └── app.log               # Persistent application log file
├── core/
│   ├── config.py             # App settings (Pydantic BaseSettings)
│   ├── schemas.py            # Anonymized Pydantic models (Extractor, Evaluator, JD)
│   ├── job_descriptions.py   # English official JD criteria & prompt formatter
│   ├── pdf_parser.py         # Stage 1: MinerU v4 Cloud API & pypdf fallback
│   ├── extractor.py          # Stage 2: Anonymized Gemma / Gemini Extractor
│   └── evaluator.py          # Stage 3: Anonymized Gemma / Gemini Evaluator
├── api/
│   ├── main.py               # FastAPI REST application & logging configuration
│   └── dependencies.py       # FastAPI dependency providers
└── README.md                 # Project documentation
```

---

## ⚡ Quick Start

### 1. Setup Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --only-binary=:all: -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your keys:
```ini
GOOGLE_API_KEY=your_google_ai_studio_api_key_here
MINERU_API_KEY=your_mineru_cloud_api_key_here
GEMMA_MODEL_NAME=gemma-4b
LLM_TEMPERATURE=0.2
```

### 3. Run FastAPI Application
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

---

## 🧪 Testing Methods

### Option A: Command Line Testing (cURL)
```powershell
curl.exe -X POST "http://127.0.0.1:8000/evaluate-resume" `
  -H "accept: application/json" `
  -F "file=@C:\path\to\your\resume.pdf"
```

### Option B: Python CLI Helper Script
```powershell
.\.venv\Scripts\python.exe scratch/test_pdf_file.py "C:\path\to\your\resume.pdf"
```

### Option C: Interactive Swagger UI
1. Open **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)** in your browser.
2. Click `POST /evaluate-resume` ➜ **Try it out** ➜ Upload PDF ➜ Click **Execute**.

---

## 📝 Application Logs & Latency Debugging

Logs are written to standard output and persisted in `logs/app.log`:

```powershell
# View live application logs & timing metrics
Get-Content -Path "logs/app.log" -Wait -Tail 30
```

Log entry format:
```text
2026-08-19 17:33:51 | api.main | INFO | [API TIMING METRICS] Total Latency: 139.519s | Stage 1 (Parser): 74.567s | Stage 2 (Extractor): 23.258s | Stage 3 (Evaluator): 41.693s
```

## Sample Output

Below is the output for the test_data/cv.pdf:

```json
{"candidate_name":"First Last","target_position":"AI & Data Solution Intern","overall_score":75.25,"recommendation":"Recommend","overall_reasoning":"The candidate is a technically proficient engineer with a strong background in traditional Machine Learning and Deep Learning. They possess the mathematical and programming foundation necessary to excel in an AI role. However, there is a misalignment between the candidate's experience (Traditional ML/Anomaly Detection) and the specific requirements of this 'AI & Data Solution' role, which emphasizes LLMs, Prompt Engineering, and API-driven automation. While they lack direct experience with the modern LLM stack (LangChain, Prompt Tuning, n8n), their strong STEM background and ML internship suggest they have the capacity to bridge this gap quickly.","education_and_experience":{"score":95.0,"reasoning":"The candidate holds a degree in Electrical Engineering, which is a core STEM field, and has demonstrated a clear and consistent interest in AI and Machine Learning through both internships and academic projects. This aligns perfectly with the top tier of the rubric.","key_highlights":["Bachelor of Science in Electrical Engineering (STEM field)","Professional experience as a Machine Learning Intern","Strong academic and practical focus on AI and data-driven solutions"],"missing_requirements":[]},"skills":{"score":75.0,"reasoning":"The candidate has impressive hands-on experience in software engineering and traditional ML projects. However, the rubric for the top score requires experience with LLMs, prompt tuning, and API automation, none of which are present in the profile. They fit well into the 70-89 range for general software/ML experience.","key_highlights":["Hands-on experience with Deep Learning for anomaly detection","Experience in predictive modeling and customer segmentation","Software development experience (Junior Software Developer role)"],"missing_requirements":["No experience with LLM application development","No evidence of prompt tuning or context engineering","Lack of experience with API/JSON automation pipelines"]},"knowledge":{"score":75.0,"reasoning":"The candidate has a very strong grasp of traditional ML and Deep Learning. While NLP is listed, the profile lacks the specific 'modern AI' knowledge required for this role, such as LLMs and RAG, which are central to the Job Description.","key_highlights":["Strong foundation in Machine Learning algorithms and Deep Learning","Experience with Predictive Modeling and Anomaly Detection","NLP listed as a domain of knowledge"],"missing_requirements":["No explicit mention of Large Language Models (LLMs)","No mention of RAG (Retrieval-Augmented Generation)","Lack of evidence regarding automation workflow principles"]},"tools":{"score":60.0,"reasoning":"The candidate is highly proficient in traditional ML tools. However, they are missing the specific 'integration' and 'automation' tools required for this role, such as REST APIs, JSON, and Prompt Engineering. The absence of SQL and Cloud experience further lowers the score relative to the specific JD requirements.","key_highlights":["Proficient in the Python data science stack (TensorFlow, Scikit-Learn, Numpy, SciPy)","Experience with Big Data tools (Apache Spark) and Orchestration (Kubernetes)","Proficiency in R"],"missing_requirements":["No mention of REST APIs or JSON handling","No experience with Prompt or Context Engineering tools","Missing preferred tools: SQL, n8n, and Cloud Platforms (AWS/GCP/Azure)"]}}
```
