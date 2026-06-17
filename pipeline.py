"""
SLR Pipeline — ported from SLR_Final.ipynb v4.4
All heavy ML logic lives here; app.py is pure Streamlit UI.
"""
from __future__ import annotations

import io
import json
import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

warnings.filterwarnings("ignore")

# ── Hyper-parameters (mirrors notebook defaults) ─────────────────────────────
QDI_TARGET   = 0.40
CB_TARGET    = 0.10
TC_TARGET    = 0.15
TD_TARGET    = 0.70
WSS95_TARGET = 0.30

BM25_WEIGHT  = 0.40
SBERT_WEIGHT = 0.60
MMR_LAMBDA   = 0.70
MMR_POOL     = 200
MMR_SELECT   = 80

K_MIN = 2
K_MAX = 12

OA_CONCEPT_SCORE = 0.55
OA_CONCEPT_LEVEL = 4

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]

TOP_VENUES = {
    "nature", "science", "cell", "lancet", "nejm", "bmj", "jama",
    "ieee transactions", "acm transactions", "neurips", "icml", "iclr",
    "cvpr", "eccv", "iccv", "aaai", "ijcai", "sigkdd", "sigir",
    "jmlr", "artificial intelligence", "pattern recognition",
    "information processing", "machine learning", "data mining",
    "neural networks", "expert systems", "knowledge-based systems",
    "computers & education", "educational technology", "plos",
}

# Academic stopwords — terms common to nearly every abstract that dilute
# TF-IDF cluster centroids and TC keyword quality.
ACADEMIC_STOPWORDS = frozenset({
    "study", "paper", "research", "propose", "proposed", "method", "methods",
    "approach", "approaches", "present", "presented", "result", "results",
    "show", "shown", "shows", "use", "used", "using", "work", "review",
    "analysis", "provide", "provides", "novel", "new", "also", "however",
    "furthermore", "additionally", "therefore", "thus", "hence", "demonstrate",
    "demonstrated", "demonstrates", "investigate", "investigated", "explore",
    "explored", "examine", "examined", "evaluate", "evaluated", "assess",
    "assessed", "compare", "compared", "develop", "developed", "design",
    "designed", "implement", "implemented", "apply", "applied", "achieve",
    "achieved", "obtain", "obtained", "improve", "improved", "significantly",
    "based", "existing", "previous", "recent", "current", "various", "different",
    "several", "many", "large", "small", "high", "low", "important", "effective",
    "efficient", "performance", "system", "model", "models", "data", "dataset",
    "datasets", "experiment", "experiments", "experimental", "benchmark",
    "state", "art", "outperform", "outperforms", "significantly", "overall",
})


# ── Paper dataclass ───────────────────────────────────────────────────────────
@dataclass
class Paper:
    id: str
    title: str
    abstract: str
    year: Optional[int] = None
    cited_by: int = 0
    doi: Optional[str] = None
    authors: list = field(default_factory=list)
    journal: str = ""
    concepts: list = field(default_factory=list)
    cluster_id: int = -1
    screen_score: float = 0.0
    quality_score: float = 0.0
    decision: str = ""
    rationale: str = ""
    relevance_score: int = 3
    relevance_reason: str = ""
    relevance: float = 0.0
    bm25_score: float = 0.0
    sbert_score: float = 0.0
    mmr_rank: int = 0


# ── Gemini helpers ────────────────────────────────────────────────────────────
def call_gemini(prompt: str, api_key: str) -> str:
    if not api_key:
        return ""
    try:
        from google import genai as genai_sdk
        client = genai_sdk.Client(api_key=api_key)
        for model in GEMINI_MODELS:
            try:
                response = client.models.generate_content(model=model, contents=prompt)
                return response.text or ""
            except Exception as e:
                err = str(e).lower()
                if any(x in err for x in ["503", "overloaded", "404", "not found", "deprecated", "unavailable"]):
                    continue
                raise
    except ImportError:
        pass
    except Exception:
        pass
    return ""


def parse_json(text: str) -> Any:
    if not text:
        return None
    text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return None


# ── HTTP helper ────────────────────────────────────────────────────────────────
def _get(url: str, timeout: int = 15) -> Optional[dict]:
    try:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "SLR-Dashboard/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def _decode_abstract(inv: Optional[dict]) -> str:
    if not inv:
        return ""
    try:
        idx: dict[int, str] = {}
        for word, positions in inv.items():
            for pos in positions:
                idx[pos] = word
        return " ".join(idx[i] for i in sorted(idx))
    except Exception:
        return ""


# ── Rule-based keyword fallback ───────────────────────────────────────────────
def _topic_fallback(topic: str) -> dict:
    words = re.findall(r"\b\w{4,}\b", topic.lower())[:5]
    if not words:
        words = topic.split()[:5]
    pad = ["study", "research", "analysis", "evaluation", "method"]
    base = {
        "Population":   ([topic] + [f"{w} subjects" for w in words[:4]])[:5],
        "Intervention": ([f"{w} method" for w in words] + pad)[:5],
        "Comparison":   ([f"baseline {w}" for w in words[:3]] + ["comparison", "baseline"])[:5],
        "Outcome":      ([f"{w} performance" for w in words[:3]] + ["accuracy", "efficiency"])[:5],
        "Study_Type":   ["systematic review", "meta-analysis", "survey", "experiment", "clinical trial"],
    }
    for k in base:
        base[k] = (base[k] + pad)[:5]
    return base


# ── SBERT loader — SPECTER2 cascade ──────────────────────────────────────────
# Try academic-domain SPECTER2 first; fall back to general-purpose MiniLM.
# SPECTER2 is trained on S2ORC citation contexts and gives better semantic
# similarity for scientific paper retrieval than general encoders.
SBERT_MODEL_NAME: str = "unknown"

def load_sbert():
    global SBERT_MODEL_NAME
    from sentence_transformers import SentenceTransformer
    for candidate in ["allenai/specter2_base", "all-MiniLM-L6-v2"]:
        try:
            model = SentenceTransformer(candidate)
            SBERT_MODEL_NAME = candidate
            return model
        except Exception:
            continue
    raise RuntimeError("No sentence transformer model could be loaded")


# ── Topical gate ──────────────────────────────────────────────────────────────
def apply_topical_gate(papers: list, exclusions: list) -> tuple[list, list]:
    """
    Hard filter: remove papers whose title or abstract contains any exclusion
    term (case-insensitive whole-word match).  Returns (kept, removed).
    """
    if not exclusions:
        return papers, []

    # Compile each exclusion term as a whole-word pattern once
    patterns = []
    for term in exclusions:
        try:
            patterns.append(re.compile(r"\b" + re.escape(term.lower()) + r"\b"))
        except re.error:
            pass

    kept, removed = [], []
    for p in papers:
        haystack = ((p.title or "") + " " + (p.abstract or "")).lower()
        if any(pat.search(haystack) for pat in patterns):
            removed.append(p)
        else:
            kept.append(p)
    return kept, removed


# ── Module 1 ──────────────────────────────────────────────────────────────────
def run_module1(topic: str, api_key: str, cb=None, sbert_model=None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    if cb:
        cb("Generating PICO keyword matrix...")

    matrix = None
    exclusions: list = []
    synonyms: dict = {}
    rationale: dict = {}

    if api_key:
        prompt = f"""You are a systematic review expert.
Topic: "{topic}"

Generate a PICO keyword matrix (5 rows × 5 keywords) for a systematic literature review.
Also provide exclusion terms and synonyms for BM25 expansion.

Return ONLY valid JSON with no extra text:
{{
  "matrix": {{
    "Population": ["kw1","kw2","kw3","kw4","kw5"],
    "Intervention": ["kw1","kw2","kw3","kw4","kw5"],
    "Comparison": ["kw1","kw2","kw3","kw4","kw5"],
    "Outcome": ["kw1","kw2","kw3","kw4","kw5"],
    "Study_Type": ["kw1","kw2","kw3","kw4","kw5"]
  }},
  "exclusions": ["term1","term2","term3","term4","term5","term6","term7","term8"],
  "synonyms": {{"keyword": ["syn1","syn2","syn3"]}},
  "rationale": {{
    "Population": "why these terms",
    "Intervention": "why these terms",
    "Comparison": "why these terms",
    "Outcome": "why these terms",
    "Study_Type": "why these terms"
  }}
}}"""
        result = call_gemini(prompt, api_key)
        parsed = parse_json(result)
        if parsed and isinstance(parsed, dict) and "matrix" in parsed:
            matrix = parsed.get("matrix", {})
            exclusions = parsed.get("exclusions", [])
            synonyms = parsed.get("synonyms", {})
            rationale = parsed.get("rationale", {})

    if not matrix:
        if cb:
            cb("Using rule-based keyword generation (no API key or parse failed)...")
        matrix = _topic_fallback(topic)

    flat = [kw for row in matrix.values() for kw in row]
    flat_expanded = list(flat)
    for syns in synonyms.values():
        if isinstance(syns, list):
            flat_expanded.extend(syns)

    if cb:
        cb(f"Generated {len(flat)} keywords across {len(matrix)} PICO rows. Computing QDI...")

    # QDI computation — use cached model if provided, else try load, fall back to TF-IDF
    dists: list[float] = []
    qdi_method = "TF-IDF char n-grams"
    try:
        sbert = sbert_model or load_sbert()
        embs = sbert.encode(flat, convert_to_numpy=True, show_progress_bar=False)
        sims = cosine_similarity(embs)
        n = len(flat)
        dists = [1.0 - float(sims[i][j]) for i in range(n) for j in range(i + 1, n)]
        qdi_method = "SBERT"
    except Exception:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        embs = vec.fit_transform(flat).toarray()
        sims = cosine_similarity(embs)
        n = len(flat)
        dists = [1.0 - float(sims[i][j]) for i in range(n) for j in range(i + 1, n)]

    qdi = float(np.mean(dists)) if dists else 0.0

    # Per-row QDI (always via TF-IDF for speed)
    rows = list(matrix.keys())
    row_qdis: list[float] = []
    for row_kws in matrix.values():
        try:
            rv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            re_embs = rv.fit_transform(row_kws).toarray()
            re_sims = cosine_similarity(re_embs)
            rd = [1.0 - float(re_sims[i][j]) for i in range(len(row_kws)) for j in range(i + 1, len(row_kws))]
            row_qdis.append(float(np.mean(rd)) if rd else 0.0)
        except Exception:
            row_qdis.append(0.0)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(dists, bins=20, color="#4C72B0", edgecolor="white", alpha=0.85)
    axes[0].axvline(qdi, color="red", linestyle="--", label=f"QDI = {qdi:.3f}")
    axes[0].axvline(QDI_TARGET, color="green", linestyle=":", label=f"Target >= {QDI_TARGET}")
    axes[0].set_xlabel("Pairwise Distance")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Keyword Pairwise Distance Distribution")
    axes[0].legend()

    colors = ["#2ecc71" if v >= QDI_TARGET else "#e74c3c" for v in row_qdis]
    axes[1].barh(rows, row_qdis, color=colors)
    axes[1].axvline(QDI_TARGET, color="green", linestyle="--", label=f"Target >= {QDI_TARGET}")
    axes[1].set_xlabel("Diversity Score")
    axes[1].set_title("Per-Row Keyword Diversity")
    axes[1].legend()

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    qdi_fig = buf.read()
    plt.close(fig)

    if cb:
        cb(f"QDI = {qdi:.3f} (method: {qdi_method})")

    return dict(
        matrix=matrix,
        flat=flat,
        flat_expanded=flat_expanded,
        exclusions=exclusions,
        synonyms=synonyms,
        rationale=rationale,
        qdi=qdi,
        qdi_method=qdi_method,
        qdi_fig=qdi_fig,
        dists=dists,
    )


# ── Module 2 ──────────────────────────────────────────────────────────────────
def run_module2(topic: str, m1_flat: list, api_key: str, cb=None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import urllib.parse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans

    # ── Layer 1: OpenAlex ────────────────────────────────────────────────────
    if cb:
        cb("Layer 1: Fetching papers from OpenAlex...")

    oa_concepts: dict[str, float] = {}
    oa_papers: list[Paper] = []
    seen_ids: set = set()

    for q in m1_flat[:15]:
        fields = "id,title,abstract_inverted_index,publication_year,cited_by_count,doi,authorships,primary_location,concepts"
        url = (
            f"https://api.openalex.org/works"
            f"?search={urllib.parse.quote(q)}"
            f"&per-page=50&filter=has_abstract:true"
            f"&select={fields}"
        )
        data = _get(url)
        if not (data and "results" in data):
            continue
        for w in data["results"]:
            pid = w.get("id", "")
            if pid in seen_ids:
                continue
            abstract = _decode_abstract(w.get("abstract_inverted_index"))
            if not abstract or len(abstract) < 50:
                continue
            seen_ids.add(pid)

            journal = ""
            loc = w.get("primary_location") or {}
            src = loc.get("source") or {}
            journal = src.get("display_name", "")

            authors = []
            for a in (w.get("authorships") or [])[:5]:
                auth = a.get("author", {})
                insts = a.get("institutions") or [{}]
                inst = insts[0] if insts else {}
                authors.append({"name": auth.get("display_name", ""), "affiliation": inst.get("display_name", "")})

            concepts = [
                {"name": c["display_name"], "score": c["score"]}
                for c in (w.get("concepts") or [])
                if c.get("score", 0) >= OA_CONCEPT_SCORE and c.get("level", 99) <= OA_CONCEPT_LEVEL
            ]

            paper = Paper(
                id=pid,
                title=w.get("title", ""),
                abstract=abstract,
                year=w.get("publication_year"),
                cited_by=w.get("cited_by_count", 0),
                doi=w.get("doi"),
                authors=authors,
                journal=journal,
                concepts=concepts,
            )
            oa_papers.append(paper)
            for c in concepts:
                oa_concepts[c["name"]] = max(oa_concepts.get(c["name"], 0), c["score"] * 1.00)

    if cb:
        cb(f"OpenAlex: {len(oa_papers)} papers, {len(oa_concepts)} concepts")

    # ── Layer 2: SemanticScholar ──────────────────────────────────────────────
    if cb:
        cb("Layer 2: SemanticScholar fields of study...")

    ss_concepts: dict[str, float] = {}
    for q in m1_flat[:10]:
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/search"
            f"?query={urllib.parse.quote(q)}&fields=fieldsOfStudy&limit=15"
        )
        data = _get(url)
        if data and "data" in data:
            for p in data["data"]:
                for f in (p.get("fieldsOfStudy") or []):
                    ss_concepts[str(f)] = ss_concepts.get(str(f), 0) + 0.80

    if cb:
        cb(f"SemanticScholar: {len(ss_concepts)} concepts")

    # ── Layer 3: Gemini synthesis ─────────────────────────────────────────────
    gemini_concepts: dict[str, float] = {}
    if api_key and oa_papers:
        if cb:
            cb("Layer 3: Gemini concept extraction (batches of 5)...")
        for i in range(0, min(60, len(oa_papers)), 5):
            chunk = oa_papers[i : i + 5]
            texts = "\n\n".join(
                f"[{j+1}] {p.title}\n{p.abstract[:300]}" for j, p in enumerate(chunk)
            )
            prompt = f"""You are building a knowledge graph for a systematic review on: "{topic}"

Extract 3-5 key research concepts from each abstract below that are relevant to this topic.
Return ONLY JSON: {{"concepts": ["concept1", "concept2", ...]}}

Papers:
{texts}"""
            result = call_gemini(prompt, api_key)
            parsed = parse_json(result)
            if parsed and "concepts" in parsed:
                for c in parsed["concepts"]:
                    gemini_concepts[str(c)] = gemini_concepts.get(str(c), 0) + 0.60

    if cb:
        cb(f"Gemini: {len(gemini_concepts)} concepts")

    # ── Layer 4: SBERT cluster discovery (offline) ────────────────────────────
    if cb:
        cb("Layer 4: SBERT/TF-IDF cluster concept discovery (offline)...")

    sbert_concepts: dict[str, float] = {}
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1000, stop_words="english")
        mat = vec.fit_transform(m1_flat)
        k = min(5, len(m1_flat))
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(mat)
        feat_names = vec.get_feature_names_out()
        for cidx in range(k):
            center = km.cluster_centers_[cidx]
            top_idx = center.argsort()[::-1][:5]
            for idx in top_idx:
                term = feat_names[idx]
                sbert_concepts[term] = sbert_concepts.get(term, 0) + 0.40
    except Exception:
        pass

    if cb:
        cb(f"SBERT offline: {len(sbert_concepts)} concepts")

    # ── Compute CB ────────────────────────────────────────────────────────────
    orig_names = {n.lower() for n in m1_flat}
    all_concept_detail: dict[str, tuple[float, str]] = {}

    for n, w in oa_concepts.items():
        all_concept_detail[n] = (w, "OpenAlex")
    for n, w in ss_concepts.items():
        if n not in all_concept_detail:
            all_concept_detail[n] = (w, "SemanticScholar")
    for n, w in gemini_concepts.items():
        if n not in all_concept_detail:
            all_concept_detail[n] = (w, "Gemini")
    for n, w in sbert_concepts.items():
        if n not in all_concept_detail:
            all_concept_detail[n] = (w, "SBERT")

    new_concepts = [n for n in all_concept_detail if n.lower() not in orig_names]
    total_w = sum(w for w, _ in all_concept_detail.values()) or 1.0
    new_w = sum(all_concept_detail[n][0] for n in new_concepts)
    cb_score = new_w / total_w

    cb_layers = {
        "OpenAlex": len(oa_concepts),
        "SemanticScholar": len(ss_concepts),
        "Gemini": len(gemini_concepts),
        "SBERT": len(sbert_concepts),
    }

    if cb:
        cb(f"CB = {cb_score:.3f} | {len(new_concepts)} new concepts discovered")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    axes[0].bar(list(cb_layers.keys()), list(cb_layers.values()), color=colors)
    axes[0].set_xlabel("Source Layer")
    axes[0].set_ylabel("Concepts Found")
    axes[0].set_title(f"Knowledge Graph Layer Contributions\nCB = {cb_score:.3f} (Target >= {CB_TARGET})")

    source_weights: dict[str, float] = {}
    for _, (w, src) in all_concept_detail.items():
        source_weights[src] = source_weights.get(src, 0) + w
    if source_weights:
        sw_colors = colors[: len(source_weights)]
        axes[1].pie(
            list(source_weights.values()),
            labels=list(source_weights.keys()),
            autopct="%1.1f%%",
            colors=sw_colors,
        )
        axes[1].set_title("Concept Weight by Source")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    cb_fig = buf.read()
    plt.close(fig)

    return dict(
        cb=cb_score,
        cb_layers=cb_layers,
        new_concepts=new_concepts,
        all_concepts=list(all_concept_detail.keys()),
        concept_detail=all_concept_detail,
        papers=oa_papers,
        cb_fig=cb_fig,
    )


# ── Module 3b ─────────────────────────────────────────────────────────────────
def run_module3b(papers: list, topic: str, rq: str, pico: str, api_key: str, cb=None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if cb:
        cb(f"Evaluating paper relevance ({min(80, len(papers))} papers)...")

    eval_papers = papers[:80]

    for i in range(0, len(eval_papers), 5):
        chunk = eval_papers[i : i + 5]

        if api_key:
            texts = "\n\n".join(
                f"[{j+1}] Title: {p.title}\nAbstract: {p.abstract[:400]}"
                for j, p in enumerate(chunk)
            )
            prompt = f"""Rate the relevance of each paper for this systematic review.

Research Question: {rq or topic}
Inclusion Criteria: {pico or "Standard SLR: peer-reviewed, directly relevant to topic"}

Papers:
{texts}

Return a JSON array (one entry per paper in order):
[{{"id": 1, "score": 4, "reason": "brief reason"}}, ...]

Score 1-5: 1=irrelevant, 3=partially relevant, 5=highly relevant.
Base the score on the inclusion criteria above."""
            result = call_gemini(prompt, api_key)
            parsed = parse_json(result)
            if isinstance(parsed, list):
                for j, p in enumerate(chunk):
                    entry = next(
                        (e for e in parsed if str(e.get("id", "")) == str(j + 1)), {}
                    )
                    try:
                        p.relevance_score = max(1, min(5, int(entry.get("score", 3))))
                    except (TypeError, ValueError):
                        p.relevance_score = 3
                    p.relevance_reason = str(entry.get("reason", ""))
                    p.relevance = p.relevance_score / 5.0
                continue

        # Rule-based fallback
        topic_words = set(re.findall(r"\b\w{4,}\b", topic.lower()))
        for p in chunk:
            abs_words = set(re.findall(r"\b\w{4,}\b", (p.abstract or "").lower()))
            overlap = len(topic_words & abs_words) / max(len(topic_words), 1)
            score = min(5, max(1, round(1 + overlap * 8)))
            p.relevance_score = score
            p.relevance = score / 5.0

    scores = [p.relevance_score for p in eval_papers]
    avg_rel = float(np.mean(scores)) / 5.0 if scores else 0.0
    std_rel = float(np.std(scores)) if scores else 0.0
    high_rel = [p for p in eval_papers if p.relevance_score >= 4]
    low_rel = [p for p in eval_papers if p.relevance_score <= 2]

    # R_weighted — citation-weighted mean relevance (SAA metric).
    # log1p(citations) weight so high-impact papers contribute more;
    # floor of 0.5 ensures uncited papers are not zeroed out.
    if eval_papers:
        weights = [math.log1p(p.cited_by) + 0.5 for p in eval_papers]
        total_w = sum(weights)
        r_weighted = sum(p.relevance_score * w for p, w in zip(eval_papers, weights)) / (total_w * 5.0)
    else:
        r_weighted = 0.0

    if cb:
        cb(f"Relevance: avg={avg_rel*5:.2f}/5 | R_weighted={r_weighted:.3f} | high={len(high_rel)} | low={len(low_rel)}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(scores, bins=range(1, 7), color="#3498db", edgecolor="white", align="left", alpha=0.85)
    axes[0].set_xlabel("Relevance Score (1-5)")
    axes[0].set_ylabel("Number of Papers")
    axes[0].set_title(f"Relevance Score Distribution\nMean = {avg_rel*5:.2f}/5")
    axes[0].set_xticks(range(1, 6))

    cited = [p.cited_by for p in eval_papers]
    relev = [p.relevance_score for p in eval_papers]
    axes[1].scatter(relev, cited, alpha=0.6, color="#e74c3c")
    axes[1].set_xlabel("Relevance Score")
    axes[1].set_ylabel("Citation Count")
    axes[1].set_title("Relevance vs. Citation Count")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    rel_fig = buf.read()
    plt.close(fig)

    return dict(
        scored_papers=eval_papers,
        scores=scores,
        avg_relevance=avg_rel,
        std_relevance=std_rel,
        r_weighted=r_weighted,
        high_relevance=high_rel,
        low_relevance=low_rel,
        rel_fig=rel_fig,
    )


# ── Module 3 ──────────────────────────────────────────────────────────────────
def run_module3(papers: list, m1_flat_expanded: list, rq: str, exclusions: list = None, cb=None, sbert_model=None) -> dict:
    if not papers:
        return dict(ranked=[], method="N/A — no papers to rank")

    # ── Topical gate ─────────────────────────────────────────────────────────
    # Hard filter: drop papers whose title/abstract contains any exclusion term.
    # Safety net: if the gate would leave fewer than MMR_SELECT papers, skip it
    # (better to rank contaminated results than to return nothing).
    n_before = len(papers)
    gate_removed: list = []
    if exclusions:
        kept, removed = apply_topical_gate(papers, exclusions)
        if len(kept) >= MMR_SELECT:
            papers = kept
            gate_removed = removed
            if cb:
                cb(f"Topical gate: removed {len(removed)} papers ({n_before} -> {len(kept)})")
        else:
            if cb:
                cb(f"Topical gate skipped: would leave only {len(kept)} papers (need >={MMR_SELECT})")

    abstracts = [p.abstract or "" for p in papers]
    query_text = rq or " ".join(m1_flat_expanded[:10])

    if cb:
        cb("Computing BM25 scores...")

    # BM25
    try:
        from rank_bm25 import BM25Okapi
        tokenized = [a.lower().split() for a in abstracts]
        bm25 = BM25Okapi(tokenized)
        bm25_raw = np.array(bm25.get_scores(query_text.lower().split()), dtype=float)
    except ImportError:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = TfidfVectorizer()
        mat = vec.fit_transform(abstracts + [query_text])
        bm25_raw = cosine_similarity(mat[-1:], mat[:-1])[0]

    bm25_min, bm25_max = bm25_raw.min(), bm25_raw.max()
    bm25_norm = (bm25_raw - bm25_min) / (bm25_max - bm25_min + 1e-9)

    if cb:
        cb("Computing SBERT semantic scores...")

    # SBERT
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    try:
        _sbert = sbert_model or load_sbert()
        doc_embs = _sbert.encode(abstracts, convert_to_numpy=True, show_progress_bar=False)
        q_emb = _sbert.encode([query_text], convert_to_numpy=True)
        sbert_raw = cos_sim(q_emb, doc_embs)[0]
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec2 = TfidfVectorizer()
        mat2 = vec2.fit_transform(abstracts + [query_text])
        sbert_raw = cos_sim(mat2[-1:], mat2[:-1])[0]

    s_min, s_max = sbert_raw.min(), sbert_raw.max()
    sbert_norm = (sbert_raw - s_min) / (s_max - s_min + 1e-9)

    hybrid = BM25_WEIGHT * bm25_norm + SBERT_WEIGHT * sbert_norm

    for i, p in enumerate(papers):
        p.bm25_score = float(bm25_norm[i])
        p.sbert_score = float(sbert_norm[i])
        p.screen_score = float(hybrid[i])

    pool = sorted(papers, key=lambda p: p.screen_score, reverse=True)[:MMR_POOL]

    if cb:
        cb(f"Applying MMR (lambda={MMR_LAMBDA}) to select {MMR_SELECT} papers...")

    # MMR selection
    pool_abstracts = [p.abstract or "" for p in pool]
    try:
        _sbert = sbert_model or load_sbert()
        pool_embs = _sbert.encode(pool_abstracts, convert_to_numpy=True, show_progress_bar=False)
        q_emb_single = _sbert.encode([query_text], convert_to_numpy=True)[0]

        selected_idx: list[int] = []
        candidate_idx = list(range(len(pool)))
        scores_rel = cos_sim([q_emb_single], pool_embs)[0]

        for rank in range(min(MMR_SELECT, len(pool))):
            if not candidate_idx:
                break
            if not selected_idx:
                best = max(candidate_idx, key=lambda i: scores_rel[i])
            else:
                sel_embs = pool_embs[selected_idx]
                scores_div = cos_sim(pool_embs, sel_embs).max(axis=1)
                mmr_val = {
                    i: MMR_LAMBDA * scores_rel[i] - (1 - MMR_LAMBDA) * scores_div[i]
                    for i in candidate_idx
                }
                best = max(mmr_val, key=mmr_val.get)
            selected_idx.append(best)
            candidate_idx.remove(best)
            pool[best].mmr_rank = rank + 1

        ranked = [pool[i] for i in selected_idx]
    except Exception:
        for i, p in enumerate(pool[:MMR_SELECT]):
            p.mmr_rank = i + 1
        ranked = pool[:MMR_SELECT]

    method = f"Hybrid BM25({BM25_WEIGHT}) + SBERT({SBERT_WEIGHT}) + MMR(lambda={MMR_LAMBDA})"
    if exclusions:
        method += f" + topical gate (-{len(gate_removed)})"
    if cb:
        cb(f"Selected {len(ranked)} papers via {method}")

    return dict(
        ranked=ranked,
        method=method,
        gate_removed=gate_removed,
        n_before_gate=n_before,
        n_after_gate=len(papers),
    )


# ── Module 4 ──────────────────────────────────────────────────────────────────
def run_module4(ranked_papers: list, cb=None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.metrics.pairwise import cosine_similarity

    n = len(ranked_papers)
    if n < 4:
        return dict(k=1, clusters={0: ["insufficient papers"]}, tc=0.0, td=0.0, cluster_fig=None, sil_scores={})

    if cb:
        cb("Building TF-IDF matrix for clustering...")

    abstracts = [p.abstract or "" for p in ranked_papers]
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    combined_stops = list(ENGLISH_STOP_WORDS | ACADEMIC_STOPWORDS)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words=combined_stops)
    tfidf_mat = vec.fit_transform(abstracts).toarray()
    feat_names = vec.get_feature_names_out()

    if cb:
        cb(f"Finding optimal k in [{K_MIN}, {min(K_MAX, n-1)}] via silhouette...")

    sil_scores: dict[int, float] = {}
    for k in range(K_MIN, min(K_MAX, n - 1) + 1):
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(tfidf_mat)
            if len(set(labels)) >= 2:
                sil_scores[k] = float(silhouette_score(tfidf_mat, labels))
        except Exception:
            pass

    k_opt = max(sil_scores, key=sil_scores.get) if sil_scores else K_MIN

    if cb:
        cb(f"Optimal k = {k_opt}. Running final KMeans (n_init=20)...")

    km_final = KMeans(n_clusters=k_opt, random_state=42, n_init=20)
    labels = km_final.fit_predict(tfidf_mat)

    for i, p in enumerate(ranked_papers):
        p.cluster_id = int(labels[i])

    clusters: dict[int, list[str]] = {}
    for c in range(k_opt):
        c_idx = [i for i, l in enumerate(labels) if l == c]
        c_mean = tfidf_mat[c_idx].mean(axis=0)
        top_idx = c_mean.argsort()[::-1][:10]
        clusters[c] = [feat_names[i] for i in top_idx]

    # Topic Coherence — sliding-window c_npmi (Röder et al., 2015).
    # Window W=10 captures local syntactic co-occurrence within abstracts,
    # which is a better signal than document-level co-occurrence.
    # Bigram keywords decomposed word-by-word before window matching.
    _W = 10  # window size (tokens)

    def _kw_parts(kw: str) -> list[str]:
        return re.findall(r"\b\w+\b", kw.lower())

    def _kw_in_win(parts: list[str], window_set: set) -> bool:
        return all(p in window_set for p in parts)

    def _sliding_npmi(kws: list[str], docs: list[str]) -> float:
        if not docs:
            return 0.0
        # Build all sliding windows across the cluster's documents
        all_wins: list[set] = []
        for doc in docs:
            tokens = re.findall(r"\b\w+\b", doc.lower())
            for i in range(len(tokens)):
                all_wins.append(set(tokens[i: i + _W]))

        total = len(all_wins)
        if total == 0:
            return 0.0

        kws7 = kws[:7]
        kw_parts_list = [_kw_parts(kw) for kw in kws7]
        scores: list[float] = []
        for ii in range(len(kws7)):
            for jj in range(ii + 1, len(kws7)):
                p1_parts  = kw_parts_list[ii]
                p2_parts  = kw_parts_list[jj]
                cnt1  = sum(1 for w in all_wins if _kw_in_win(p1_parts, w))
                cnt2  = sum(1 for w in all_wins if _kw_in_win(p2_parts, w))
                cnt12 = sum(1 for w in all_wins if _kw_in_win(p1_parts, w) and _kw_in_win(p2_parts, w))
                p1  = cnt1  / total
                p2  = cnt2  / total
                p12 = cnt12 / total
                if p12 > 0 and p1 > 0 and p2 > 0 and p12 < 1.0:
                    pmi   = math.log(p12 / (p1 * p2))
                    denom = -math.log(p12)
                    if denom != 0:
                        scores.append(max(-1.0, min(1.0, pmi / denom)))
        return float(np.mean(scores)) if scores else 0.0

    # Compute TC using each cluster's own documents as the reference corpus
    # (keywords are cluster-specific, so within-cluster co-occurrence is the right signal)
    tc_scores = []
    for c, kws in clusters.items():
        c_idx  = [i for i, l in enumerate(labels) if l == c]
        c_docs = [abstracts[i] for i in c_idx]
        tc_scores.append(_sliding_npmi(kws, c_docs))
    tc = float(np.mean(tc_scores)) if tc_scores else 0.0

    # Topic Diversity (cosine distance between cluster term embeddings)
    all_kws = [kw for kws in clusters.values() for kw in kws[:5]]
    td = 0.0
    try:
        dv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        kw_embs = dv.fit_transform(all_kws).toarray()
        sims = cosine_similarity(kw_embs)
        n_kw = len(all_kws)
        td_vals = [1.0 - float(sims[i][j]) for i in range(n_kw) for j in range(i + 1, n_kw)]
        td = float(np.mean(td_vals)) if td_vals else 0.0
    except Exception:
        pass

    if cb:
        cb(f"TC = {tc:.3f} | TD = {td:.3f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if sil_scores:
        ks = sorted(sil_scores.keys())
        ss = [sil_scores[k] for k in ks]
        axes[0].plot(ks, ss, "b-o", markerfacecolor="red")
        axes[0].axvline(k_opt, color="green", linestyle="--", label=f"Optimal k={k_opt}")
        axes[0].set_xlabel("Number of Clusters (k)")
        axes[0].set_ylabel("Silhouette Score")
        axes[0].set_title("Silhouette Score vs. k")
        axes[0].legend()

    cluster_sizes = [sum(1 for l in labels if l == c) for c in range(k_opt)]
    axes[1].bar(range(k_opt), cluster_sizes, color="#4C72B0")
    axes[1].set_xlabel("Cluster ID")
    axes[1].set_ylabel("Papers")
    axes[1].set_title("Cluster Size Distribution")
    axes[1].set_xticks(range(k_opt))

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    cluster_fig = buf.read()
    plt.close(fig)

    return dict(k=k_opt, clusters=clusters, tc=tc, td=td, cluster_fig=cluster_fig, sil_scores=sil_scores)


# ── Quality helpers ───────────────────────────────────────────────────────────
def _journal_quality(journal: str) -> float:
    jl = journal.lower()
    for v in TOP_VENUES:
        if v in jl:
            return 0.85
    if any(x in jl for x in ["ieee", "acm", "springer", "elsevier", "wiley", "taylor"]):
        return 0.65
    if any(x in jl for x in ["arxiv", "preprint", "biorxiv", "medrxiv"]):
        return 0.30
    if journal.strip():
        return 0.45
    return 0.20


def _quality_score(paper: Paper) -> float:
    jq = _journal_quality(paper.journal)
    cit_score = min(1.0, math.log1p(paper.cited_by) / 10.0)
    rel_bonus = (paper.relevance or 0.0) * 0.20
    quality = 0.50 * jq + 0.30 * cit_score + 0.20 * rel_bonus
    return min(1.0, max(0.0, quality))


# ── Module 5 ──────────────────────────────────────────────────────────────────
def run_module5(ranked_papers: list, pico: str, api_key: str, topic: str, cb=None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if cb:
        cb("Computing quality scores for all papers...")

    for p in ranked_papers:
        p.quality_score = _quality_score(p)

    # Rule-based pass
    decisions: list[tuple] = []
    borderline: list[Paper] = []

    for p in ranked_papers:
        if p.quality_score >= 0.65:
            p.decision = "include"
            p.rationale = "High quality: strong journal/citation profile"
            decisions.append((p, "include", p.quality_score))
        elif p.quality_score < 0.20:
            p.decision = "exclude"
            p.rationale = "Low quality indicators"
            decisions.append((p, "exclude", p.quality_score))
        else:
            borderline.append(p)

    if cb:
        n_inc = sum(1 for _, d, _ in decisions if d == "include")
        n_exc = sum(1 for _, d, _ in decisions if d == "exclude")
        cb(f"Rule-based: {n_inc} include | {n_exc} exclude | {len(borderline)} borderline → Gemini")

    # Gemini screening for borderline
    if borderline:
        if api_key:
            for i in range(0, len(borderline), 5):
                chunk = borderline[i : i + 5]
                texts = "\n\n".join(
                    f"[{j+1}] Title: {p.title}\nAbstract: {p.abstract[:400]}\n"
                    f"Journal: {p.journal} | Citations: {p.cited_by}"
                    for j, p in enumerate(chunk)
                )
                prompt = f"""Screen these papers for a systematic review.
Topic: {topic}
Criteria: {pico or "Standard SLR: peer-reviewed, relevant to topic, sufficient methodology"}

Papers:
{texts}

Return JSON array (one entry per paper):
[{{"id": 1, "decision": "include", "rationale": "brief reason"}}, ...]

Decision must be exactly "include" or "exclude"."""
                result = call_gemini(prompt, api_key)
                parsed = parse_json(result)
                if isinstance(parsed, list):
                    for j, p in enumerate(chunk):
                        entry = next((e for e in parsed if str(e.get("id", "")) == str(j + 1)), {})
                        p.decision = "include" if str(entry.get("decision", "")).lower() == "include" else "exclude"
                        p.rationale = str(entry.get("rationale", "Borderline — Gemini screened"))
                        decisions.append((p, p.decision, p.quality_score))
                else:
                    for p in chunk:
                        p.decision = "include" if p.quality_score >= 0.40 else "exclude"
                        p.rationale = "Borderline — rule fallback"
                        decisions.append((p, p.decision, p.quality_score))
        else:
            for p in borderline:
                p.decision = "include" if p.quality_score >= 0.40 else "exclude"
                p.rationale = "Borderline — rule-based (no API key)"
                decisions.append((p, p.decision, p.quality_score))

    included = [p for p in ranked_papers if p.decision == "include"]
    excluded = [p for p in ranked_papers if p.decision != "include"]

    # WSS@95
    total = len(decisions)
    n_include = len(included)
    if n_include == 0 or total == 0:
        wss95 = 0.0
        wss_detail = dict(n_total=total, n_include=n_include, papers_saved=0, cutoff_rank=total)
    else:
        target_found = math.ceil(n_include * 0.95)
        sorted_by_q = sorted(decisions, key=lambda x: x[2], reverse=True)
        found = 0
        cutoff = total
        for rank, (_, dec, _) in enumerate(sorted_by_q, 1):
            if dec == "include":
                found += 1
            if found >= target_found:
                cutoff = rank
                break
        papers_saved = total - cutoff
        wss95 = papers_saved / total
        wss_detail = dict(n_total=total, n_include=n_include, papers_saved=papers_saved, cutoff_rank=cutoff)

    if cb:
        cb(f"Screening done: {len(included)} included | {len(excluded)} excluded | WSS@95 = {wss95:.3f}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].bar(["Included", "Excluded"], [len(included), len(excluded)], color=["#2ecc71", "#e74c3c"])
    axes[0].set_ylabel("Papers")
    axes[0].set_title("Screening Decisions")

    inc_q = [p.quality_score for p in included] or [0]
    exc_q = [p.quality_score for p in excluded] or [0]
    axes[1].boxplot([inc_q, exc_q], labels=["Included", "Excluded"])
    axes[1].set_ylabel("Quality Score")
    axes[1].set_title("Quality Score Distribution")

    sorted_by_q2 = sorted(decisions, key=lambda x: x[2], reverse=True)
    cumulative_inc = []
    found2 = 0
    for _, dec, _ in sorted_by_q2:
        if dec == "include":
            found2 += 1
        cumulative_inc.append(found2 / max(n_include, 1))
    axes[2].plot(range(1, len(cumulative_inc) + 1), cumulative_inc, "b-", linewidth=2)
    axes[2].axhline(0.95, color="red", linestyle="--", label="95% recall target")
    if wss_detail["cutoff_rank"] < total:
        axes[2].axvline(wss_detail["cutoff_rank"], color="green", linestyle=":", label=f"Cutoff @ {wss_detail['cutoff_rank']}")
    axes[2].set_xlabel("Papers Reviewed (by quality rank)")
    axes[2].set_ylabel("Cumulative Recall")
    axes[2].set_title(f"WSS@95 = {wss95:.3f} (Target >= {WSS95_TARGET})")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    screen_fig = buf.read()
    plt.close(fig)

    return dict(
        included=included,
        excluded=excluded,
        wss95=wss95,
        wss_detail=wss_detail,
        decisions=decisions,
        screen_fig=screen_fig,
    )
