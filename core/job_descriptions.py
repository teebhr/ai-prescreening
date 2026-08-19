"""
Pre-configured Job Descriptions for evaluation.
Contains official criteria for the AI & Data Solution Intern position in English.
Adheres strictly to the JobDescriptionResponse schema.
"""

from core.schemas import JobDescriptionResponse, Requirements, Tools

OFFICIAL_AI_DATA_INTERN_JD_TEXT = """
Position: AI & Data Solution Intern

Responsibilities:
- Collaborate with users or business development teams to gather and clarify system requirements.
- Design, develop, and tune prompt instructions to optimize AI application performance.
- Design system architecture, operational workflows, and application integration for AI solutions.
- Leverage Large Language Models (LLMs) to develop AI applications.
- Test, benchmark, and evaluate AI application performance and accuracy.
- Work closely with software engineering teams to deploy AI applications into production systems.

Qualifications:
- Proficient in Python programming, prompt engineering, and context engineering.
- Excellent analytical thinking and problem-solving skills.
- Passionate about AI, automation systems, and data-driven solutions.
- Solid foundational understanding of Natural Language Processing (NLP) and Machine Learning concepts.
- Hands-on experience working with APIs, JSON data, or automation pipelines.
- Preferred: Experience with tools such as n8n, SQL, Docker, or Cloud Platforms (AWS/GCP/Azure) is a strong plus.
"""

DEFAULT_AI_DATA_INTERN_JD = {
    "position_title": "AI & Data Solution Intern",
    "responsibilities": [
        "Collaborate with users or business development teams to gather and clarify system requirements.",
        "Design, develop, and tune prompt instructions to optimize AI application performance.",
        "Design system architecture, operational workflows, and application integration for AI solutions.",
        "Leverage Large Language Models (LLMs) to develop AI applications.",
        "Test, benchmark, and evaluate AI application performance and accuracy.",
        "Work closely with software engineering teams to deploy AI applications into production systems."
    ],
    "qualifications": [
        "Proficient in Python programming, prompt engineering, and context engineering.",
        "Excellent analytical thinking and problem-solving skills.",
        "Passionate about AI, automation systems, and data-driven solutions.",
        "Solid foundational understanding of Natural Language Processing (NLP) and Machine Learning concepts.",
        "Hands-on experience working with APIs, JSON data, or automation pipelines.",
        "Preferred: Experience with tools such as n8n, SQL, Docker, or Cloud Platforms (AWS/GCP/Azure) is a strong plus."
    ],
    "requirements": {
        "education_and_experience": [
            "Studying or recently graduated in Computer Science, Data Science, AI, Computer Engineering, Statistics, or related STEM field.",
            "Demonstrated interest and project experience in AI, automation systems, or data-driven solutions."
        ],
        "skills": [
            "Proficient in Python programming.",
            "Prompt engineering and Context engineering.",
            "Strong analytical thinking and problem-solving capabilities.",
            "Requirement gathering, system workflow design, and AI application performance evaluation."
        ],
        "knowledge": [
            "Foundational understanding of Natural Language Processing (NLP) and Machine Learning concepts.",
            "Understanding of Large Language Models (LLMs) and application development principles.",
            "Automation workflow principles and data pipeline integration."
        ],
        "tools": {
            "programming_languages": ["Python", "SQL"],
            "foundation": ["Large Language Models (LLMs)", "LangChain", "NLP", "Machine Learning", "REST API", "JSON"],
            "infrastructure": ["Docker"],
            "automation": ["n8n", "Automation Pipelines"],
            "cloud_platforms": ["AWS", "Google Cloud Platform (GCP)", "Microsoft Azure"]
        }
    }
}


def get_ai_data_intern_jd() -> JobDescriptionResponse:
    """Returns JobDescriptionResponse schema object for AI & Data Solution Intern."""
    return JobDescriptionResponse(**DEFAULT_AI_DATA_INTERN_JD)


def _format_bullets(items: list) -> str:
    """Format list items into bullet points."""
    return "\n".join(f"   - {item}" for item in items)


def get_formatted_jd(custom_jd: str = None) -> str:
    """
    Format job description into readable string format for prompt context.
    If custom_jd is provided, returns custom_jd; otherwise uses formatted official JD in English.
    """
    if custom_jd and custom_jd.strip():
        return custom_jd.strip()

    jd = DEFAULT_AI_DATA_INTERN_JD
    reqs = jd["requirements"]
    tools = reqs["tools"]

    edu_str = _format_bullets(reqs['education_and_experience'])
    skills_str = _format_bullets(reqs['skills'])
    knowledge_str = _format_bullets(reqs['knowledge'])

    tools_prog = _format_bullets(tools['programming_languages'])
    tools_found = _format_bullets(tools['foundation'])
    tools_infra = _format_bullets(tools['infrastructure'])
    tools_auto = _format_bullets(tools['automation'])
    tools_cloud = _format_bullets(tools['cloud_platforms'])

    formatted = f"""Target Position: {jd['position_title']}

Responsibilities:
{_format_bullets(jd['responsibilities'])}

Qualifications:
{_format_bullets(jd['qualifications'])}

Key Requirements:
1. Education & Experience:
{edu_str}

2. Skills:
{skills_str}

3. Knowledge:
{knowledge_str}

4. Tools:
   Programming Languages:
{tools_prog}
   Foundation / AI Frameworks:
{tools_found}
   Infrastructure & Databases:
{tools_infra}
   Automation Tools:
{tools_auto}
   Cloud Platforms:
{tools_cloud}
"""
    return formatted
