import re
import datetime
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from collections import defaultdict
from collections import Counter
from math import sqrt
import numpy as np

try:
    from utils import COMMON_SKILLS as UTILS_COMMON_SKILLS
except Exception:
    UTILS_COMMON_SKILLS = []

# Lazy imports for heavy libraries
_EMBED_MODEL = None
_CROSS_ENCODER = None
_NER_PIPE = None
_EXECUTOR = ThreadPoolExecutor(max_workers=3)
_EMBED_FUTURE = None
_CROSS_ENCODER_FUTURE = None
_NER_FUTURE = None

def get_embed_model(timeout: float = 2.5):
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        global _EMBED_FUTURE
        if _EMBED_FUTURE is None:
            def _load():
                from sentence_transformers import SentenceTransformer
                return SentenceTransformer('all-distilroberta-v1')

            _EMBED_FUTURE = _EXECUTOR.submit(_load)
        try:
            _EMBED_MODEL = _EMBED_FUTURE.result(timeout=timeout)
        except FuturesTimeoutError:
            return None
        except Exception:
            return None
    return _EMBED_MODEL

def get_cross_encoder(timeout: float = 2.5):
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        global _CROSS_ENCODER_FUTURE
        if _CROSS_ENCODER_FUTURE is None:
            def _load():
                from sentence_transformers import CrossEncoder
                return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

            _CROSS_ENCODER_FUTURE = _EXECUTOR.submit(_load)
        try:
            _CROSS_ENCODER = _CROSS_ENCODER_FUTURE.result(timeout=timeout)
        except FuturesTimeoutError:
            return None
        except Exception:
            return None
    return _CROSS_ENCODER

def get_ner_pipeline(model_name='jjzha/jobbert-base-cased', timeout: float = 2.5):
    global _NER_PIPE
    if _NER_PIPE is None:
        global _NER_FUTURE
        if _NER_FUTURE is None:
            def _load():
                from transformers import pipeline
                return pipeline('token-classification', model=model_name, aggregation_strategy='simple')

            _NER_FUTURE = _EXECUTOR.submit(_load)
        try:
            _NER_PIPE = _NER_FUTURE.result(timeout=timeout)
        except FuturesTimeoutError:
            return None
        except Exception:
            return None
    return _NER_PIPE

# Simple abbreviation dictionary
ABBR = {
    'aws': 'amazon web services',
    'ml': 'machine learning',
    'ci/cd': 'continuous integration and continuous deployment',
    'db': 'database'
}

SKILL_CANONICAL_MAP = {
    'aws': 'amazon web services',
    'ml': 'machine learning',
    'ci/cd': 'continuous integration and continuous deployment',
    'ci cd': 'continuous integration and continuous deployment',
}

SKILL_VOCAB = [
    'python', 'javascript', 'java', 'c++', 'c#', 'go', 'rust', 'php', 'ruby', 'sql',
    'flask', 'django', 'fastapi', 'express', 'spring', 'rails', 'laravel', 'asp.net',
    'postgresql', 'mysql', 'sqlite', 'mongodb', 'redis', 'cassandra', 'dynamodb', 'oracle',
    'html', 'css', 'react', 'vue', 'angular', 'tailwind', 'bootstrap',
    'git', 'docker', 'kubernetes', 'jenkins', 'aws', 'amazon web services', 'azure', 'gcp', 'google cloud platform', 'ci/cd', 'continuous integration and continuous deployment',
    'numpy', 'pandas', 'scipy', 'scikit-learn', 'sklearn', 'pytorch', 'tensorflow', 'keras', 'machine learning', 'ml', 'nlp', 'transformers', 'deep learning',
    'rest', 'api', 'graphql', 'soap', 'http', 'websocket', 'agile', 'testing', 'linux', 'windows', 'unix',
    'backend', 'frontend', 'devops', 'data analysis', 'data science', 'containerization', 'database', 'framework', 'architecture', 'analytics'
]

COMMON_SKILLS = sorted(set(UTILS_COMMON_SKILLS + SKILL_VOCAB))


def canonicalize_skill(skill: str) -> str:
    return SKILL_CANONICAL_MAP.get(skill.lower(), skill.lower())


def _contains_skill(text: str, skill: str) -> bool:
    escaped = re.escape(skill.lower())
    pattern = rf'(?<![a-z0-9]){escaped}(?![a-z0-9])'
    return re.search(pattern, text) is not None

def normalize_text(text: str) -> str:
    if not text:
        return ''
    s = text.lower()
    for a,b in ABBR.items():
        s = re.sub(r'\b'+re.escape(a)+r'\b', b, s)
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def segment_pdf_by_layout(doc):
    """Segment a PyMuPDF document into logical sections.
    Returns dict with keys like 'experience','skills','summary','education','body'.
    """
    if doc is None:
        return {}
    segments = defaultdict(str)
    last_section = 'body'
    for page in doc:
        # get blocks and spans
        try:
            blocks = page.get_text('dict').get('blocks', [])
        except Exception:
            # fallback to raw text
            txt = page.get_text()
            segments['body'] += '\n' + txt
            continue
        for b in blocks:
            if b.get('type') != 0:
                continue
            for line in b.get('lines', []):
                line_text = ''.join([sp.get('text','') for sp in line.get('spans', [])]).strip()
                if not line_text:
                    continue
                # heading heuristics
                lt = line_text.strip()
                if len(lt) < 120 and (lt.isupper() or lt.endswith(':') or re.match(r'^[A-Z][A-Za-z\s]{2,}$', lt)):
                    key = lt.lower().rstrip(':').strip()
                    if 'experience' in key or 'employment' in key:
                        last_section = 'experience'
                    elif 'skill' in key:
                        last_section = 'skills'
                    elif 'education' in key:
                        last_section = 'education'
                    elif 'summary' in key or 'profile' in key or 'objective' in key:
                        last_section = 'summary'
                    else:
                        # unknown heading start a named section
                        last_section = re.sub(r'[^a-z0-9]+', '_', key)
                    segments[last_section] += '\n' + lt
                else:
                    segments[last_section] += '\n' + line_text
    # normalize
    for k in list(segments.keys()):
        segments[k] = normalize_text(segments[k])
    return dict(segments)

ONTOLOGY = {
    'pandas': ['python','data analysis','data science'],
    'numpy': ['python','data analysis'],
    'flask': ['python','web framework','backend'],
    'docker': ['devops','containerization'],
    'postgresql': ['sql','database'],
}

def expand_ontology(skills):
    expanded = set()
    for s in skills:
        canonical = canonicalize_skill(s)
        expanded.add(canonical)
        for p in ONTOLOGY.get(canonical.lower(), []):
            expanded.add(p)
    return sorted(expanded)

def extract_skills_rule(text: str):
    if not text:
        return []
    lower = text.lower()
    found = set()
    for skill in COMMON_SKILLS:
        if _contains_skill(lower, skill):
            found.add(canonicalize_skill(skill))
    return sorted(found)

def ner_extract_with_experience(resume_text: str):
    # Returns {'entities': [skill,...], 'skill_experience': {skill: years}}
    if not resume_text:
        return {'entities': [], 'skill_experience': {}}
    ner = None
    try:
        ner = get_ner_pipeline()
    except Exception:
        ner = None
    skills = []
    if ner:
        try:
            ents = ner(resume_text)
            for e in ents:
                txt = (e.get('word') or e.get('text') or '').lower()
                if txt:
                    skills.append(canonicalize_skill(txt))
        except Exception:
            skills = []

    # fallback: rule-based extraction if NER not available
    if not skills:
        skills = extract_skills_rule(resume_text)

    # approximate experience linking by finding year ranges near tokens
    skill_exp = {}
    # find date-like spans
    date_spans = [(m.group(0), m.start()) for m in re.finditer(r'(19|20)\d{2}\s*[-–]\s*(present|(19|20)\d{2})', resume_text, flags=re.I)]
    for s in skills:
        idx = resume_text.lower().find(s)
        years = 0
        if idx != -1 and date_spans:
            # choose nearest span
            nearest = min(date_spans, key=lambda x: abs(x[1]-idx))
            span = nearest[0]
            m = re.search(r'(19|20)\d{2}', span)
            if m:
                start = int(m.group(0))
                m2 = re.search(r'(present|(19|20)\d{2})', span, flags=re.I)
                if m2:
                    if 'present' in m2.group(0).lower():
                        end = datetime.datetime.now().year
                    else:
                        end = int(re.search(r'(19|20)\d{2}', m2.group(0)).group(0))
                    years = max(0, end - start)
        skill_exp[s] = years
    return {'entities': sorted(set(skills)), 'skill_experience': skill_exp}

def tfidf_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    try:
        tokens_a = re.findall(r"\b[a-z0-9+.#/-]{2,}\b", normalize_text(a))
        tokens_b = re.findall(r"\b[a-z0-9+.#/-]{2,}\b", normalize_text(b))
        if not tokens_a or not tokens_b:
            return 0.0

        stop_words = {
            'the', 'and', 'for', 'with', 'from', 'that', 'this', 'you', 'your', 'are', 'was', 'were',
            'have', 'has', 'had', 'will', 'can', 'able', 'into', 'onto', 'over', 'under', 'using', 'use'
        }
        filtered_a = [t for t in tokens_a if t not in stop_words]
        filtered_b = [t for t in tokens_b if t not in stop_words]
        if not filtered_a or not filtered_b:
            return 0.0

        combined = filtered_a + filtered_b
        doc_freq = Counter(set(filtered_a))
        doc_freq.update(set(filtered_b))
        total_docs = 2

        def build_vector(tokens):
            counts = Counter(tokens)
            vector = {}
            for term, count in counts.items():
                idf = 1.0 + (total_docs / (1 + doc_freq.get(term, 0)))
                vector[term] = count * idf
            return vector

        vec_a = build_vector(filtered_a)
        vec_b = build_vector(filtered_b)
        if not vec_a or not vec_b:
            return 0.0

        common_terms = set(vec_a) & set(vec_b)
        numerator = sum(vec_a[t] * vec_b[t] for t in common_terms)
        denom_a = sqrt(sum(v * v for v in vec_a.values()))
        denom_b = sqrt(sum(v * v for v in vec_b.values()))
        if not denom_a or not denom_b:
            return 0.0
        return float(numerator / (denom_a * denom_b))
    except Exception:
        return 0.0

def jaccard_similarity(a: str, b: str) -> float:
    """Compute lexical overlap using Jaccard similarity on normalized tokens."""
    if not a or not b:
        return 0.0
    try:
        tokens_a = set(re.findall(r"\b[a-z0-9+.#/-]{2,}\b", normalize_text(a)))
        tokens_b = set(re.findall(r"\b[a-z0-9+.#/-]{2,}\b", normalize_text(b)))
        if not tokens_a or not tokens_b:
            return 0.0
        return float(len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b)))
    except Exception:
        return 0.0

def embedding_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    try:
        model = get_embed_model()
        if model is None:
            return 0.0
        emb = model.encode([a,b], convert_to_tensor=True)
        from sentence_transformers import util
        return float(util.cos_sim(emb[0], emb[1]).item())
    except Exception:
        return 0.0

def cross_encoder_rerank(pairs):
    if not pairs:
        return []
    try:
        ce = get_cross_encoder()
        if ce is None:
            return []
        inputs = [(q,c) for q,c in pairs]
        scores = ce.predict(inputs)
        return list(scores)
    except Exception:
        return []

def keyword_stuffing_penalty(text: str, threshold=8.0) -> float:
    if not text:
        return 1.0
    try:
        tokens = re.findall(r"\b[a-z0-9+.#/-]{2,}\b", normalize_text(text))
        if not tokens:
            return 1.0
        counts = Counter(tokens)
        values = list(counts.values())
        top = max(values)
        avg = (sum(values) / len(values)) + 1e-9
        ratio = top/avg
        if ratio > threshold:
            penalty = max(0.2, 1.0 - (ratio - threshold) / ratio)
            return float(penalty)
        return 1.0
    except Exception:
        return 1.0

def hybrid_score(jd_text: str, resume_segment: str, weight_embed=0.7, weight_tfidf=0.3) -> float:
    jd = normalize_text(jd_text)
    seg = normalize_text(resume_segment)
    emb_sim = embedding_similarity(jd, seg)
    tfidf_sim = tfidf_similarity(jd, seg)
    score = weight_embed * emb_sim + weight_tfidf * tfidf_sim
    return float(score)

def score_breakdown(jd_text: str, resume_segment: str, weight_embed=0.7, weight_tfidf=0.3):
    """Return a structured set of scoring signals for a JD/resume pair."""
    jd = normalize_text(jd_text)
    seg = normalize_text(resume_segment)
    tfidf = tfidf_similarity(jd, seg)
    embed = embedding_similarity(jd, seg)
    jaccard = jaccard_similarity(jd, seg)
    hybrid = (weight_embed * embed) + (weight_tfidf * tfidf)
    return {
        'tfidf': float(tfidf),
        'embedding': float(embed),
        'jaccard': float(jaccard),
        'hybrid': float(hybrid),
    }

# Simple resume completeness (kept lightweight)
def calculate_resume_completeness(resume_text: str) -> int:
    if not resume_text:
        return 0
    lower = resume_text.lower()
    section_aliases = {
        'summary': ['summary', 'professional summary', 'profile', 'objective', 'about me', 'about'],
        'experience': ['experience', 'work experience', 'employment', 'work history', 'projects'],
        'education': ['education', 'degree', 'university', 'college', 'graduat', 'bachelor', 'master'],
        'skills': ['skills', 'technical skills', 'core competencies', 'competencies'],
    }

    found_sections = 0
    for aliases in section_aliases.values():
        if any(alias in lower for alias in aliases):
            found_sections += 1

    email_hit = re.search(r'\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b', lower) is not None
    phone_hit = re.search(r'(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}', lower) is not None
    url_hit = any(token in lower for token in ['linkedin.com', 'github.com', 'portfolio', 'website'])
    if email_hit or phone_hit or url_hit:
        found_sections += 1

    skill_hits = len(set(extract_skills_rule(resume_text)))

    section_score = (found_sections / 5) * 50
    skill_score = min(skill_hits, 10) * 2
    word_count = len(resume_text.split())
    length_score = min((word_count / 300) * 20, 20)
    bullets = resume_text.count('-') + resume_text.count('•') + resume_text.count('*')
    format_score = min((bullets / 10) * 10, 10)
    total = section_score + skill_score + length_score + format_score
    return int(min(round(total), 100))
