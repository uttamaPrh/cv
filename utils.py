import re
from collections import Counter

SKILL_CATEGORIES = {
    "Languages": ["python", "javascript", "java", "c++", "c#", "go", "rust", "php", "ruby", "sql"],
    "Web Frameworks": ["flask", "django", "fastapi", "express", "spring", "rails", "laravel", "asp.net"],
    "Databases": ["postgresql", "mysql", "sqlite", "mongodb", "redis", "cassandra", "dynamodb", "oracle"],
    "Frontend": ["html", "css", "react", "vue", "angular", "tailwind", "bootstrap"],
    "Tools & DevOps": ["git", "docker", "kubernetes", "jenkins", "aws", "azure", "gcp", "ci/cd"],
    "Data & ML": ["numpy", "pandas", "scipy", "scikit-learn", "pytorch", "tensorflow", "keras", "machine learning", "nlp", "transformers", "deep learning"],
    "APIs & Protocols": ["rest", "api", "graphql", "soap", "http", "websocket"],
    "Other": ["agile", "testing", "linux", "windows", "unix"]
}

COMMON_SKILLS = []
for category_skills in SKILL_CATEGORIES.values():
    COMMON_SKILLS.extend(category_skills)
COMMON_SKILLS = list(set(COMMON_SKILLS))


def get_skill_category(skill):
    """Get the category of a skill."""
    for category, skills in SKILL_CATEGORIES.items():
        if skill in skills:
            return category
    return "Other"


def extract_entities(text):
    """Extract skills from text and return categorized results."""
    lower_text = text.lower()
    skills = []
    for skill in COMMON_SKILLS:
        if re.search(rf"\b{re.escape(skill)}\b", lower_text):
            skills.append(skill)
    return {"SKILL": skills}


def categorize_skills(skills):
    """Organize skills by category."""
    categorized = {}
    for skill in skills:
        category = get_skill_category(skill)
        if category not in categorized:
            categorized[category] = []
        categorized[category].append(skill)
    return categorized


def assess_experience_level(resume_text, matched_skills, matched_skill_count):
    """Estimate experience level based on keywords and skill count."""
    lower_text = resume_text.lower()
    
    senior_keywords = ["lead", "senior", "architect", "principal", "staff", "10+ years", "years of experience", "managed team", "mentored"]
    mid_keywords = ["intermediate", "mid", "5-10 years", "team lead", "project lead", "developed", "designed", "implemented"]
    
    senior_score = sum(1 for kw in senior_keywords if kw in lower_text)
    mid_score = sum(1 for kw in mid_keywords if kw in lower_text)
    
    # Consider skill count
    skill_level = matched_skill_count / max(1, len(COMMON_SKILLS)) * 100
    
    if senior_score >= 2 or skill_level > 60:
        return "Senior", "🔵 Senior Level"
    elif mid_score >= 2 or skill_level > 40:
        return "Mid", "🟡 Mid Level"
    else:
        return "Junior", "🟢 Junior Level"


def calculate_resume_completeness(resume_text):
    """Calculate resume completeness score."""
    score = 0
    checks = {
        "Professional Summary": ["summary", "objective", "about"],
        "Experience": ["experience", "work", "employment", "worked"],
        "Projects": ["projects", "portfolio", "built"],
        "Education": ["education", "degree", "graduated", "university", "bachelor", "master"],
        "Skills": ["skills", "technical", "competencies"],
        "Contact Info": ["email", "phone", "linkedin", "github"]
    }
    
    lower_text = resume_text.lower()
    found_sections = 0
    
    for section, keywords in checks.items():
        if any(kw in lower_text for kw in keywords):
            found_sections += 1
    
    # Base score from sections (max 40%)
    section_score = (found_sections / len(checks)) * 40
    
    # Word count score (max 30%)
    word_count = len(resume_text.split())
    length_score = min((word_count / 300) * 30, 30)
    
    # Formatting/density score (max 30%)
    line_count = len(resume_text.split('\n'))
    bullet_count = resume_text.count('•') + resume_text.count('-') + resume_text.count('*')
    format_score = min((bullet_count / 10) * 20, 20)
    format_score += min((line_count / 30) * 10, 10)
    
    total_score = section_score + length_score + format_score
    return min(round(total_score), 100)
