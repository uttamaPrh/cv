from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os
import fitz
import re
from utils import categorize_skills, assess_experience_level
from nlp_engine import (
    normalize_text,
    segment_pdf_by_layout,
    extract_skills_rule,
    expand_ontology,
    ner_extract_with_experience,
    hybrid_score,
    jaccard_similarity,
    score_breakdown,
    cross_encoder_rerank,
    keyword_stuffing_penalty,
    calculate_resume_completeness,
    COMMON_SKILLS,
)

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

GENERIC_SKILL_EXCLUSIONS = {
    'backend', 'frontend', 'framework', 'architecture', 'design', 'development',
    'developer', 'programming', 'coding', 'software', 'application', 'system',
    'job', 'role', 'responsibility', 'experience', 'skills', 'technical', 'project'
}


def is_display_skill(skill: str) -> bool:
    return skill not in GENERIC_SKILL_EXCLUSIONS

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def extract_text_pymupdf(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        page_text = page.get_text()
        if page_text:
            text += page_text + "\n"
    doc.close()
    return text.strip()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    resume_file = request.files.get('resume')
    job_desc = request.form.get('job_description', '')

    if not resume_file or not job_desc.strip():
        return "Resume file or job description missing.", 400

    filename = secure_filename(resume_file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    resume_file.save(save_path)

    # Load document and segment
    doc = fitz.open(save_path)
    segments = segment_pdf_by_layout(doc)
    raw_text = extract_text_pymupdf(save_path)
    # choose prioritized segments
    experience = segments.get('experience', '')
    skills_block = segments.get('skills', '')
    summary = segments.get('summary', '')
    body = segments.get('body', '')
    structured_text = '\n'.join([summary, experience, skills_block, body]).strip()
    analysis_text = raw_text or structured_text
    resume_text = analysis_text

    # Normalize JD and identify requirement text (use full JD for now)
    jd_norm = normalize_text(job_desc)

    # Extract skills via rule-based + ontology
    rule_skills = extract_skills_rule(analysis_text)
    expanded = expand_ontology(rule_skills)

    # NER extraction and approximate experience mapping
    ner_res = ner_extract_with_experience(analysis_text)
    ner_skills = ner_res.get('entities', [])
    skill_experience = ner_res.get('skill_experience', {})

    merged_skills = sorted(set(expanded + ner_skills))

    # Hierarchical evaluation: evaluate JD vs Experience+Skills specifically
    resume_for_eval = analysis_text

    # Hybrid scoring
    base_score = hybrid_score(jd_norm, resume_for_eval, weight_embed=0.7, weight_tfidf=0.3)
    match_score = round(base_score * 100, 2)

    # Additional scoring method: lexical overlap (Jaccard)
    jaccard_score = round(jaccard_similarity(jd_norm, resume_for_eval) * 100, 2)

    # Structured breakdown for display/debugging
    breakdown = score_breakdown(jd_norm, resume_for_eval, weight_embed=0.7, weight_tfidf=0.3)

    # Cross-encoder re-rank (optional, lightweight usage)
    sentences = [s.strip() for s in re.split(r'[\.\n]', resume_for_eval) if len(s.strip()) > 20][:30]
    pairs = [(jd_norm, s) for s in sentences[:20]]
    ce_scores = cross_encoder_rerank(pairs) if pairs else []
    ce_boost = (max(ce_scores) / 100.0) if ce_scores else 0.0

    # Combined score with small CE bonus
    combined_score = float(base_score * 0.9 + 0.1 * ce_boost)

    # Keyword stuffing penalty
    penalty = keyword_stuffing_penalty(resume_for_eval)
    final_score = max(0.0, combined_score * penalty)

    # Coverage: fraction of actionable JD skills that appear in the resume
    jd_skills = [s for s in COMMON_SKILLS if re.search(r'\b'+re.escape(s)+r'\b', jd_norm)]
    jd_display_skills = [s for s in jd_skills if is_display_skill(s)]
    resume_display_skills = [s for s in merged_skills if is_display_skill(s)]
    matched_jd_skills = [s for s in resume_display_skills if s in jd_display_skills]
    coverage_percentage = round((len(matched_jd_skills) / max(1, len(jd_display_skills))) * 100, 1) if jd_display_skills else 0.0

    # Matched / missing lists
    matched_skills = sorted(matched_jd_skills)
    missing_skills = sorted(set(jd_display_skills) - set(matched_skills))[:12]

    # Categorize matched skills
    matched_skills_categorized = categorize_skills(matched_skills)

    # Experience assessment from utils
    exp_level, exp_label = assess_experience_level(resume_text, matched_skills, len(matched_skills))

    # Resume completeness
    completeness_score = calculate_resume_completeness(analysis_text)

    # Key strengths
    important_keywords = ["api", "rest", "database", "devops", "testing", "design", "architecture"]
    key_strengths = [s for s in matched_skills if any(imp in s or s in imp for imp in important_keywords)][:6]

    # Compatibility rating
    avg_score = (final_score*100 + coverage_percentage * 0.8 + completeness_score * 0.6) / 3
    if avg_score >= 70:
        compatibility_rating = "Excellent Match"
        rating_color = "green"
    elif avg_score >= 50:
        compatibility_rating = "Good Match"
        rating_color = "blue"
    elif avg_score >= 30:
        compatibility_rating = "Fair Match"
        rating_color = "yellow"
    else:
        compatibility_rating = "Needs Improvement"
        rating_color = "red"

    # Suggestions
    suggestions = []
    if 'flask' in jd_norm and 'flask' not in resume_text.lower():
        suggestions.append('🔴 Mention your experience working with Flask or similar web frameworks.')
    if 'sql' in jd_norm and 'sql' not in resume_text.lower():
        suggestions.append('🔴 Include your experience with SQL databases.')
    if completeness_score < 60:
        suggestions.append('⚠️ Ensure your resume includes all key sections: Summary, Experience, Skills, Education, and Contact Info.')
    if penalty < 1.0:
        suggestions.append('⚠️ Resume shows signs of keyword stuffing; remove repeated keywords and add contextual detail.')

    return render_template('result.html',
                           match_score=round(final_score*100,2),
                           jaccard_score=jaccard_score,
                           tfidf_score=round(breakdown['tfidf'] * 100, 2),
                           embedding_score=round(breakdown['embedding'] * 100, 2),
                           hybrid_score=round(breakdown['hybrid'] * 100, 2),
                           cross_encoder_score=round(ce_boost * 100, 2),
                           matched_skills=matched_skills,
                           missing_skills=missing_skills,
                           suggestions=suggestions,
                           coverage_percentage=coverage_percentage,
                           exp_level=exp_label,
                           completeness_score=completeness_score,
                           compatibility_rating=compatibility_rating,
                           rating_color=rating_color,
                           matched_skills_categorized=matched_skills_categorized,
                           key_strengths=key_strengths,
                           avg_score=round(avg_score,1))


if __name__ == '__main__':
    app.run(debug=False, use_reloader=False)
