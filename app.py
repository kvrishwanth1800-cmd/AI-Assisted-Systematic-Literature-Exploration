"""
SLR Dashboard — Streamlit UI
Run with: streamlit run app.py
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd

import streamlit as st

st.set_page_config(
    page_title="SLR Dashboard",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

from pipeline import (
    call_gemini,
    load_sbert,
    apply_topical_gate,
    run_module1,
    run_module2,
    run_module3,
    run_module3b,
    run_module4,
    run_module5,
    QDI_TARGET,
    CB_TARGET,
    TC_TARGET,
    TD_TARGET,
    WSS95_TARGET,
)
import pipeline as _pipeline  # for SBERT_MODEL_NAME (set at runtime)

@st.cache_resource(show_spinner="Loading SBERT model (once)...")
def _cached_sbert():
    return load_sbert()

# ── Session defaults ──────────────────────────────────────────────────────────
for k, v in {"phase": "input", "topic": "", "rq": "", "pico": "", "api_key": ""}.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _pass(val, target):
    return "Pass" if val >= target else "Fail"


# ── Run saver ─────────────────────────────────────────────────────────────────
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _save_run(topic: str, m1: dict, m2: dict, m3b: dict, m3: dict, m4: dict, m5: dict) -> str:
    slug = re.sub(r'[^\w\s]', '', topic.lower())
    slug = re.sub(r'\s+', '_', slug).strip('_')[:60]
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
    out  = os.path.join(_BASE_DIR, "results", f"{slug}_{ts}")
    os.makedirs(out, exist_ok=True)

    def _png(key: str, src: dict, name: str):
        if src.get(key):
            with open(os.path.join(out, name), "wb") as f:
                f.write(src[key])

    def _csv(df: pd.DataFrame, name: str):
        df.to_csv(os.path.join(out, name), index=False, encoding="utf-8")

    # M1 ── keywords
    matrix = m1.get("matrix", {})
    if matrix:
        _csv(pd.DataFrame(
            [{"Category": cat, "Position": i + 1, "Keyword": kw}
             for cat, kws in matrix.items() for i, kw in enumerate(kws)]),
            "m1_keywords.csv")
    excl = m1.get("exclusions", [])
    if excl:
        with open(os.path.join(out, "m1_exclusions.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(excl))
    syns = m1.get("synonyms", {})
    if syns:
        with open(os.path.join(out, "m1_synonyms.json"), "w", encoding="utf-8") as f:
            json.dump(syns, f, indent=2)
    _png("qdi_fig", m1, "m1_qdi_chart.png")

    # M2 ── retrieved papers
    papers = m2.get("papers", [])
    if papers:
        _csv(pd.DataFrame([{
            "Title": p.title, "Year": p.year, "Journal": p.journal,
            "Citations": p.cited_by, "DOI": p.doi,
            "Abstract": (p.abstract or "")[:500],
        } for p in papers]), "m2_papers.csv")
    _png("cb_fig", m2, "m2_cb_chart.png")

    # M3b ── relevance scores
    scored = m3b.get("scored_papers", [])
    if scored:
        _csv(pd.DataFrame([{
            "Title": p.title, "Year": p.year, "Journal": p.journal,
            "Citations": p.cited_by, "Relevance": p.relevance_score,
            "Reason": p.relevance_reason, "DOI": p.doi,
        } for p in scored]), "m3b_relevance.csv")
    _png("rel_fig", m3b, "m3b_chart.png")

    # M3 ── ranked papers
    ranked = m3.get("ranked", [])
    if ranked:
        _csv(pd.DataFrame([{
            "Rank": p.mmr_rank, "Title": p.title, "Year": p.year,
            "Journal": p.journal, "Citations": p.cited_by,
            "BM25": round(p.bm25_score, 4), "SBERT": round(p.sbert_score, 4),
            "Hybrid": round(p.screen_score, 4), "DOI": p.doi,
        } for p in ranked]), "m3_ranked.csv")

    # M4 ── clusters
    clusters = m4.get("clusters", {})
    if ranked and clusters:
        _csv(pd.DataFrame([{
            "Rank": p.mmr_rank, "Title": p.title,
            "Cluster": p.cluster_id,
            "Top Terms": ", ".join(clusters.get(p.cluster_id, [])[:5]),
            "DOI": p.doi,
        } for p in ranked]), "m4_clusters.csv")
    _png("cluster_fig", m4, "m4_cluster_chart.png")

    # M5 ── screening decisions
    decisions = m5.get("decisions", [])
    if decisions:
        _csv(pd.DataFrame([{
            "Title": p.title, "Year": p.year, "Journal": p.journal,
            "Citations": p.cited_by, "Decision": dec,
            "Quality": round(p.quality_score, 4),
            "Relevance": p.relevance_score, "Rationale": p.rationale, "DOI": p.doi,
        } for p, dec, _ in decisions]), "m5_screening.csv")
    _png("screen_fig", m5, "m5_screen_chart.png")

    # Final ── included papers (CSV + JSON + bibliography)
    included = m5.get("included", [])
    if included:
        _csv(pd.DataFrame([{
            "Title": p.title, "Year": p.year, "Journal": p.journal,
            "Citations": p.cited_by, "Quality": round(p.quality_score, 4),
            "Relevance": p.relevance_score, "Cluster": p.cluster_id,
            "Rationale": p.rationale, "DOI": p.doi,
        } for p in included]), "included_papers.csv")

        with open(os.path.join(out, "included_papers.json"), "w", encoding="utf-8") as f:
            json.dump([{
                "title": p.title, "year": p.year, "journal": p.journal, "doi": p.doi,
                "doi_url": f"https://doi.org/{p.doi}" if p.doi else None,
                "cited_by": p.cited_by, "quality_score": round(p.quality_score, 4),
                "relevance_score": p.relevance_score, "cluster_id": p.cluster_id,
                "rationale": p.rationale, "abstract": (p.abstract or "")[:800],
                "authors": p.authors,
            } for p in included], f, indent=2)

        bib = []
        for i, p in enumerate(included, 1):
            auth = ", ".join(a.get("name", "") for a in (p.authors or [])[:3])
            if len(p.authors or []) > 3:
                auth += " et al."
            doi_s = f" https://doi.org/{p.doi}" if p.doi else ""
            bib.append(f'[{i}] {auth or "Unknown"}. "{p.title}". {p.journal or "N/A"}, {p.year or "N/A"}.{doi_s}')
        with open(os.path.join(out, "bibliography.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(bib))

    # Summary ── all metrics in one file
    summary = {
        "topic":     topic,
        "timestamp": ts,
        "encoder":   _pipeline.SBERT_MODEL_NAME,
        "metrics": {
            "QDI":        m1.get("qdi", 0),
            "CB":         m2.get("cb", 0),
            "TC":         m4.get("tc", 0),
            "TD":         m4.get("td", 0),
            "WSS95":      m5.get("wss95", 0),
            "R_weighted": m3b.get("r_weighted", 0),
        },
        "counts": {
            "papers_retrieved":  len(papers),
            "papers_gated_out":  st.session_state.get("gate_removed", 0),
            "papers_ranked":     len(ranked),
            "papers_included":   len(included),
            "papers_excluded":   len(m5.get("excluded", [])),
            "clusters":          m4.get("k", 0),
        },
        "keywords": {
            "flat":       m1.get("flat", []),
            "exclusions": m1.get("exclusions", []),
        },
    }
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return out


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## SLR Dashboard")
    st.caption("AI-Powered Systematic Literature Review — v4.4")
    st.markdown("**Stack:** Gemini · SBERT · BM25 · BERTopic")
    st.divider()

    if st.session_state.phase == "hil":
        m1s = st.session_state.get("m1", {})
        st.markdown("**M1 complete**")
        st.metric("QDI", f"{m1s.get('qdi', 0):.3f}", delta=_pass(m1s.get('qdi', 0), QDI_TARGET), delta_color="off")
        st.metric("Keywords", len(m1s.get("flat", [])))
        st.caption("Awaiting your keyword review...")
        st.divider()

    if st.session_state.phase == "results":
        m1s = st.session_state.get("m1", {})
        m2s = st.session_state.get("m2", {})
        m4s = st.session_state.get("m4", {})
        m5s = st.session_state.get("m5", {})

        st.markdown("**Metrics**")
        metrics = {
            "QDI": (m1s.get("qdi", 0), QDI_TARGET),
            "CB":  (m2s.get("cb", 0),  CB_TARGET),
            "TC":  (m4s.get("tc", 0),  TC_TARGET),
            "TD":  (m4s.get("td", 0),  TD_TARGET),
            "WSS@95": (m5s.get("wss95", 0), WSS95_TARGET),
        }
        for name, (val, tgt) in metrics.items():
            icon = "✅" if val >= tgt else "❌"
            st.markdown(f"{icon} **{name}** `{val:.3f}` ≥ {tgt}")

        st.divider()
        inc = m5s.get("included", [])
        exc = m5s.get("excluded", [])
        st.metric("Papers included", len(inc))
        st.metric("Papers excluded", len(exc))
        papers_all = m2s.get("papers", [])
        st.metric("Total retrieved", len(papers_all))
        st.divider()
        sp = st.session_state.get("saved_path")
        if sp:
            st.caption(f"📁 {os.path.basename(sp)}")
            if st.button("Open folder", use_container_width=True):
                os.startfile(sp)
        st.divider()

    st.markdown("**Targets**")
    st.caption(f"QDI≥{QDI_TARGET} | CB≥{CB_TARGET} | TC≥{TC_TARGET} | TD≥{TD_TARGET} | WSS≥{WSS95_TARGET}")
    st.divider()

    if st.session_state.phase != "input":
        if st.button("New SLR", use_container_width=True):
            for k in ["m1", "m2", "m3b", "m3", "m4", "m5", "_sel_all", "inc_table",
                      "hil_start", "hil_editing", "hil_editor", "gate_removed", "saved_path"]:
                st.session_state.pop(k, None)
            st.session_state.update(phase="input", topic="", rq="", pico="", api_key="")
            st.rerun()
        if st.button("Edit topic / key", use_container_width=True):
            st.session_state.phase = "input"
            st.rerun()


# =============================================================================
# INPUT
# =============================================================================
if st.session_state.phase == "input":
    st.title("Systematic Literature Review — Dashboard")
    st.markdown(
        "Enter your topic and the pipeline will generate keywords, retrieve papers, "
        "score relevance, cluster, and screen — end to end."
    )
    st.divider()

    col_l, col_r = st.columns([3, 2], gap="large")

    with col_l:
        topic = st.text_area(
            "Research Topic *",
            value=st.session_state.topic,
            placeholder="e.g. Machine learning for early detection of Alzheimer's disease",
            height=100,
        )
        rq = st.text_area(
            "Research Question  (optional — Gemini generates if blank)",
            value=st.session_state.rq,
            placeholder="e.g. What ML methods are used and what is their diagnostic accuracy?",
            height=80,
        )
        pico = st.text_area(
            "Inclusion / Exclusion Criteria  (optional)",
            value=st.session_state.pico,
            placeholder="Include: peer-reviewed, 2015-2024\nExclude: non-English, grey literature",
            height=80,
        )

    with col_r:
        api_key = st.text_input(
            "Gemini API Key  (optional)",
            value=st.session_state.api_key,
            type="password",
            placeholder="aistudio.google.com",
        )
        if api_key:
            st.success("Gemini on — full AI pipeline")
        else:
            st.info("No key — rule-based fallbacks used")

        st.divider()
        st.markdown("**Pipeline steps**")
        for step in [
            "M1 — PICO keyword matrix + QDI",
            "M2 — Knowledge graph (OpenAlex · SS · Gemini · SBERT)",
            "M3b — Relevance scoring (1-5)",
            "M3 — BM25 + SBERT + MMR retrieval",
            "M4 — KMeans clustering + silhouette",
            "M5 — Quality screening + WSS@95",
        ]:
            st.caption(step)

    st.divider()
    if st.button("Start SLR Pipeline", type="primary", disabled=not topic.strip()):
        st.session_state.update(
            topic=topic.strip(), rq=rq.strip(), pico=pico.strip(),
            api_key=api_key.strip(), phase="running"
        )
        st.rerun()

    if not topic.strip():
        st.caption("Enter a topic above to start.")


# =============================================================================
# RUNNING — Phase 1: M1 keyword generation only
# =============================================================================
elif st.session_state.phase == "running":
    title_slot = st.empty()
    title_slot.title("Running SLR Pipeline — Step 1 / 6: M1 — Keyword Matrix")
    st.markdown(f"**Topic:** {st.session_state.topic}")

    bar = st.progress(0, text="Starting...")
    status = st.empty()
    log_exp = st.expander("Live log", expanded=True)
    logs: list[str] = []

    def cb(msg: str):
        logs.append(msg)
        log_exp.markdown("\n\n".join(f"`→` {l}" for l in logs[-20:]))

    def step(pct: int, msg: str):
        bar.progress(pct, text=msg)
        status.info(msg)
        if pct == 100:
            title_slot.title("Running SLR Pipeline — Step 1 / 6: M1 — Done ✓")
        cb(msg)

    topic   = st.session_state.topic
    api_key = st.session_state.api_key

    try:
        sbert = _cached_sbert()

        step(5, "M1 — Generating PICO keyword matrix...")
        m1 = run_module1(topic, api_key, cb=cb, sbert_model=sbert)
        st.session_state.m1 = m1
        step(100, f"M1 done — QDI={m1['qdi']:.3f} — {len(m1['flat'])} keywords generated")

        time.sleep(0.5)
        st.session_state.hil_start   = time.time()
        st.session_state.hil_editing = False
        st.session_state.phase       = "hil"
        st.rerun()

    except Exception as exc:
        import traceback
        st.error(f"Pipeline error: {exc}")
        st.code(traceback.format_exc())
        if st.button("Back to input"):
            st.session_state.phase = "input"
            st.rerun()


# =============================================================================
# HIL — Human-in-the-Loop keyword review
# =============================================================================
elif st.session_state.phase == "hil":
    HIL_TIMEOUT = 15   # seconds before auto-continuing

    m1       = st.session_state.get("m1", {})
    matrix   = m1.get("matrix", {})
    qdi_val  = m1.get("qdi", 0.0)
    editing  = st.session_state.get("hil_editing", False)
    elapsed  = time.time() - st.session_state.get("hil_start", time.time())
    remaining = max(0, HIL_TIMEOUT - int(elapsed))

    st.title("Review Keyword Matrix")
    st.markdown(f"**Topic:** {st.session_state.topic}")

    # ── Top metrics row ───────────────────────────────────────────────────────
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("PICO Rows",    len(matrix))
    h2.metric("Total Keywords", len(m1.get("flat", [])))
    h3.metric("QDI Score",    f"{qdi_val:.3f}", delta=_pass(qdi_val, QDI_TARGET), delta_color="off")
    if not editing:
        h4.metric("Auto-continuing in", f"{remaining}s")
    else:
        h4.metric("Edit mode", "Active")

    st.divider()

    if not editing:
        # ── View mode with auto-countdown ─────────────────────────────────────
        col_view, col_ctrl = st.columns([3, 1])

        with col_view:
            st.markdown("### AI-Generated Keyword Matrix")
            st.caption(
                "Review the keywords below. These drive OpenAlex paper retrieval and BM25 scoring. "
                "Click **Edit Keywords** to modify, or let the timer continue automatically."
            )
            view_rows = []
            for cat, kws in matrix.items():
                row = {"PICO Category": cat}
                for i, kw in enumerate(kws, 1):
                    row[f"KW{i}"] = kw
                view_rows.append(row)
            st.dataframe(
                pd.DataFrame(view_rows).set_index("PICO Category"),
                use_container_width=True,
                height=230,
            )

            excl = m1.get("exclusions", [])
            if excl:
                st.markdown("**Exclusion terms:** " + "  ".join(f"`{e}`" for e in excl))

        with col_ctrl:
            st.markdown("### Actions")
            if remaining > 0:
                st.progress(remaining / HIL_TIMEOUT, text=f"Auto-continue in {remaining}s")
            else:
                st.info("Continuing now...")

            if st.button("Continue Now", type="primary", use_container_width=True):
                st.session_state.phase = "running_cont"
                st.rerun()

            if st.button("Edit Keywords", use_container_width=True):
                st.session_state.hil_editing = True
                st.rerun()

        # Auto-continue when timer expires
        if remaining <= 0:
            time.sleep(0.5)
            st.session_state.phase = "running_cont"
            st.rerun()
        else:
            time.sleep(1)
            st.rerun()

    else:
        # ── Edit mode ─────────────────────────────────────────────────────────
        col_edit, col_guide = st.columns([3, 1])

        with col_edit:
            st.markdown("### Edit Keyword Matrix")
            st.caption("Click any cell to edit. Keep 5 keywords per PICO row. Changes recompute QDI on Apply.")

            # Build editable dataframe — max 5 columns per row
            max_kws = max((len(v) for v in matrix.values()), default=5)
            edit_rows = []
            for cat, kws in matrix.items():
                row = {"PICO Category": cat}
                for i in range(1, max_kws + 1):
                    row[f"KW{i}"] = kws[i - 1] if i - 1 < len(kws) else ""
                edit_rows.append(row)

            edited_df = st.data_editor(
                pd.DataFrame(edit_rows).set_index("PICO Category"),
                use_container_width=True,
                height=260,
                key="hil_editor",
                column_config={
                    f"KW{i}": st.column_config.TextColumn(f"Keyword {i}", width="medium")
                    for i in range(1, max_kws + 1)
                },
            )

            st.markdown("**Exclusion terms** (shown only — edit keywords above)")
            excl = m1.get("exclusions", [])
            if excl:
                st.markdown("  ".join(f"`{e}`" for e in excl))

            ba, bb, bc = st.columns([2, 2, 3])
            apply_clicked = ba.button("Apply & Continue", type="primary", use_container_width=True)
            reset_clicked = bb.button("Reset to AI", use_container_width=True)
            bc.caption("Apply saves your edits and continues the pipeline.")

        with col_guide:
            st.markdown("### Keyword Guidelines")
            st.markdown("""
**Good keywords:**
- Specific enough to target your niche
- Cover the core concept AND synonyms
- Match how papers title/abstract themselves
- Mix broader + narrower terms per row

**PICO categories:**
- **Population** — who/what is studied (e.g. *elderly patients*, *ResNet-50*)
- **Intervention** — method/treatment (e.g. *deep learning*, *CRISPR*)
- **Comparison** — baseline or alternative (e.g. *traditional methods*, *placebo*)
- **Outcome** — what is measured (e.g. *diagnostic accuracy*, *F1 score*)
- **Study_Type** — design (e.g. *randomised trial*, *systematic review*)

**Avoid:**
- Stop-words alone (*the*, *of*, *in*)
- Identical keywords in the same row (hurts QDI)
- Overly vague terms (*study*, *research*)
- More than 5 keywords per row (extras are ignored)
""")
            st.info(f"Current QDI: **{qdi_val:.3f}** (target ≥ {QDI_TARGET})\nApplying edits recomputes this.")

        if apply_clicked or reset_clicked:
            if reset_clicked:
                # Clear the editor's session key so it reloads from the original matrix
                st.session_state.pop("hil_editor", None)
                st.session_state.hil_editing = False
                st.rerun()
            else:
                # Reconstruct matrix from edited dataframe — guard against NaN cells
                def _clean_cell(val) -> str:
                    if val is None:
                        return ""
                    try:
                        if pd.isna(val):
                            return ""
                    except (TypeError, ValueError):
                        pass
                    return str(val).strip()

                new_matrix: dict[str, list[str]] = {}
                for cat in edited_df.index:
                    kws = [
                        _clean_cell(edited_df.loc[cat, f"KW{i}"])
                        for i in range(1, max_kws + 1)
                        if _clean_cell(edited_df.loc[cat, f"KW{i}"])
                    ]
                    new_matrix[cat] = kws[:5] if kws else m1["matrix"].get(cat, [])

                new_flat = [kw for row in new_matrix.values() for kw in row]
                synonyms = m1.get("synonyms", {})
                new_flat_exp = list(new_flat)
                for syns in synonyms.values():
                    if isinstance(syns, list):
                        new_flat_exp.extend(syns)

                # Recompute QDI with TF-IDF (fast, no SBERT call)
                new_qdi = qdi_val
                if len(new_flat) >= 2:
                    try:
                        from sklearn.feature_extraction.text import TfidfVectorizer
                        from sklearn.metrics.pairwise import cosine_similarity as _csim
                        _v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
                        _e = _v.fit_transform(new_flat).toarray()
                        _s = _csim(_e)
                        _n = len(new_flat)
                        _d = [1.0 - float(_s[i][j]) for i in range(_n) for j in range(i + 1, _n)]
                        new_qdi = float(np.mean(_d)) if _d else 0.0
                    except Exception:
                        pass

                # Patch m1 in session state
                m1_updated = dict(m1)
                m1_updated["matrix"]        = new_matrix
                m1_updated["flat"]          = new_flat
                m1_updated["flat_expanded"] = new_flat_exp
                m1_updated["qdi"]           = new_qdi
                st.session_state.m1 = m1_updated
                st.session_state.hil_editing = False
                st.session_state.phase = "running_cont"
                st.rerun()


# =============================================================================
# RUNNING CONT — Phase 2: M2 → M5 after HIL review
# =============================================================================
elif st.session_state.phase == "running_cont":
    title_slot = st.empty()
    title_slot.title("Running SLR Pipeline — Step 2 / 6")
    st.markdown(f"**Topic:** {st.session_state.topic}")

    bar = st.progress(0, text="Starting M2...")
    status = st.empty()
    log_exp = st.expander("Live log", expanded=True)
    logs: list[str] = []

    # Step labels that map progress % → readable step name
    _STEP_LABELS = {
        5:   ("Step 2 / 6", "M2 — Knowledge Graph"),
        30:  ("Step 2 / 6", "M2 — Knowledge Graph"),
        32:  ("Step 2 / 6", "Generating Research Question"),
        35:  ("Step 3 / 6", "M3b — Relevance Scoring"),
        60:  ("Step 3 / 6", "M3b — Relevance Scoring"),
        62:  ("Step 4 / 6", "M3 — Hybrid Retrieval + MMR"),
        75:  ("Step 4 / 6", "M3 — Hybrid Retrieval + MMR"),
        77:  ("Step 5 / 6", "M4 — Clustering"),
        88:  ("Step 5 / 6", "M4 — Clustering"),
        90:  ("Step 6 / 6", "M5 — Quality Screening"),
        100: ("Step 6 / 6", "M5 — Quality Screening"),
    }

    def cb(msg: str):  # noqa: F811
        logs.append(msg)
        log_exp.markdown("\n\n".join(f"`→` {l}" for l in logs[-20:]))

    def step(pct: int, msg: str):  # noqa: F811
        bar.progress(pct, text=msg)
        status.info(msg)
        step_num, step_name = _STEP_LABELS.get(pct, ("...", msg))
        title_slot.title(f"Running SLR Pipeline — {step_num}: {step_name}")
        cb(msg)

    topic   = st.session_state.topic
    api_key = st.session_state.api_key
    rq      = st.session_state.rq
    pico    = st.session_state.pico
    m1      = st.session_state.m1

    try:
        sbert = _cached_sbert()

        step(5, "M2 — Building knowledge graph, fetching papers...")
        m2 = run_module2(topic, m1["flat"], api_key, cb=cb)

        # Topical gate — filter papers matching exclusion terms before any scoring
        exclusions = m1.get("exclusions", [])
        kept, gated_out = apply_topical_gate(m2["papers"], exclusions)
        if gated_out:
            cb(f"Topical gate: removed {len(gated_out)} papers matching exclusion terms "
               f"({', '.join(e for e in exclusions[:5])}{'…' if len(exclusions) > 5 else ''})")
            m2 = dict(m2, papers=kept)
        st.session_state.m2 = m2
        st.session_state["gate_removed"] = len(gated_out)
        step(30, f"M2 done — {len(m2['papers'])} papers after gate (removed {len(gated_out)}) — CB={m2['cb']:.3f}")

        if not rq and api_key:
            step(32, "Generating research question via Gemini...")
            rq = call_gemini(
                f'Write a concise PICO research question (1-2 sentences) for: "{topic}". Return only the question.',
                api_key,
            ) or topic
            st.session_state.rq = rq
        elif not rq:
            rq = topic

        step(35, "M3b — Scoring paper relevance...")
        m3b = run_module3b(m2["papers"], topic, rq, pico, api_key, cb=cb)
        st.session_state.m3b = m3b
        step(60, f"M3b done — avg relevance={m3b['avg_relevance']*5:.2f}/5")

        step(62, "M3 — Hybrid retrieval (BM25 + SBERT + MMR)...")
        m3 = run_module3(m2["papers"], m1["flat_expanded"], rq, exclusions=m1.get("exclusions", []), cb=cb, sbert_model=sbert)
        st.session_state.m3 = m3
        step(75, f"M3 done — {len(m3['ranked'])} papers ranked")

        step(77, "M4 — Clustering (silhouette-optimised KMeans)...")
        m4 = run_module4(m3["ranked"], cb=cb)
        st.session_state.m4 = m4
        step(88, f"M4 done — k={m4['k']} clusters — TC={m4['tc']:.3f}")

        step(90, "M5 — Quality screening + WSS@95...")
        m5 = run_module5(m3["ranked"], pico, api_key, topic, cb=cb)
        st.session_state.m5 = m5
        step(100, f"Done — {len(m5['included'])} included / {len(m5['excluded'])} excluded")

        # Save all results to disk
        cb("Saving results to disk...")
        try:
            saved_path = _save_run(topic, m1, m2, m3b, m3, m4, m5)
            st.session_state["saved_path"] = saved_path
            cb(f"Saved → {saved_path}")
        except Exception as save_err:
            cb(f"Warning: could not save results — {save_err}")
            st.session_state["saved_path"] = None

        time.sleep(1.0)
        st.session_state.phase = "results"
        st.rerun()

    except Exception as exc:
        import traceback
        st.error(f"Pipeline error: {exc}")
        st.code(traceback.format_exc())
        if st.button("Back to input"):
            st.session_state.phase = "input"
            st.rerun()


# =============================================================================
# RESULTS
# =============================================================================
elif st.session_state.phase == "results":
    m1  = st.session_state.get("m1", {})
    m2  = st.session_state.get("m2", {})
    m3b = st.session_state.get("m3b", {})
    m3  = st.session_state.get("m3", {})
    m4  = st.session_state.get("m4", {})
    m5  = st.session_state.get("m5", {})

    qdi    = m1.get("qdi", 0.0)
    cb_val = m2.get("cb", 0.0)
    tc     = m4.get("tc", 0.0)
    td     = m4.get("td", 0.0)
    wss    = m5.get("wss95", 0.0)
    included = m5.get("included", [])
    excluded = m5.get("excluded", [])
    ranked   = m3.get("ranked", [])

    # ── Page header ───────────────────────────────────────────────────────────
    st.title("SLR Results")
    st.markdown(f"**Topic:** {st.session_state.topic}")
    if st.session_state.rq and st.session_state.rq != st.session_state.topic:
        st.markdown(f"**RQ:** {st.session_state.rq}")

    saved_path = st.session_state.get("saved_path")
    if saved_path:
        st.success(f"Results saved to `{saved_path}`")
    elif saved_path is None and "saved_path" in st.session_state:
        st.warning("Results could not be saved to disk.")
    st.divider()

    # ── Top metrics row ───────────────────────────────────────────────────────
    r_weighted = m3b.get("r_weighted", 0.0)
    gate_removed = st.session_state.get("gate_removed", 0)
    c1, c2, c3, c4, c5, c6, c7, c8 = st.columns(8)
    c1.metric("QDI",        f"{qdi:.3f}",        delta=_pass(qdi,    QDI_TARGET),   delta_color="off")
    c2.metric("CB",         f"{cb_val:.3f}",     delta=_pass(cb_val, CB_TARGET),    delta_color="off")
    c3.metric("TC",         f"{tc:.3f}",         delta=_pass(tc,     TC_TARGET),    delta_color="off")
    c4.metric("TD",         f"{td:.3f}",         delta=_pass(td,     TD_TARGET),    delta_color="off")
    c5.metric("WSS@95",     f"{wss:.3f}",        delta=_pass(wss,    WSS95_TARGET), delta_color="off")
    c6.metric("R_weighted", f"{r_weighted:.3f}", help="Citation-weighted mean relevance (SAA metric)")
    c7.metric("Included",   len(included))
    c8.metric("Gated out",  gate_removed,        help="Papers removed by topical exclusion gate")
    st.divider()

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "Keywords",
        "Knowledge Graph",
        "Relevance",
        "Retrieval",
        "Clusters",
        "Screening",
        "Included Papers",
        "All Papers",
    ])

    # =========================================================================
    # TAB 1 — Keywords
    # =========================================================================
    with tabs[0]:
        st.subheader("Module 1 — PICO Keyword Matrix")

        qa, qb, qc, qd = st.columns(4)
        qa.metric("QDI",         f"{qdi:.3f}")
        qb.metric("Target",      f">= {QDI_TARGET}")
        qc.metric("Result",      _pass(qdi, QDI_TARGET))
        qd.metric("Total terms", len(m1.get("flat", [])))

        st.divider()

        # ── Big keyword matrix ────────────────────────────────────────────────
        matrix = m1.get("matrix", {})
        if matrix:
            st.markdown("### Keyword Matrix")
            st.markdown(
                "Each row is a PICO dimension. These terms drive paper retrieval — "
                "the more precise, the better the papers."
            )

            # Render as a clear, wide table
            df_kw = pd.DataFrame(matrix).T.reset_index()
            df_kw.columns = ["PICO Dimension", "Term 1", "Term 2", "Term 3", "Term 4", "Term 5"]
            st.dataframe(
                df_kw,
                use_container_width=True,
                hide_index=True,
                height=220,
                column_config={
                    "PICO Dimension": st.column_config.TextColumn("PICO Dimension", width="medium"),
                    "Term 1": st.column_config.TextColumn(width="medium"),
                    "Term 2": st.column_config.TextColumn(width="medium"),
                    "Term 3": st.column_config.TextColumn(width="medium"),
                    "Term 4": st.column_config.TextColumn(width="medium"),
                    "Term 5": st.column_config.TextColumn(width="medium"),
                },
            )

            # Keyword tags per row
            st.markdown("---")
            st.markdown("**All keywords by PICO row**")
            for pico_row, kws in matrix.items():
                st.markdown(f"**{pico_row}**")
                st.markdown("  ".join(f"`{k}`" for k in kws))

        st.divider()

        # ── QDI chart (native bar) ────────────────────────────────────────────
        st.markdown("### Per-Row Keyword Diversity")
        st.caption(
            "Higher = more spread-out terms within that PICO row. "
            f"Target >= {QDI_TARGET}."
        )

        rows_list = list(matrix.keys()) if matrix else []
        dists     = m1.get("dists", [])

        if rows_list:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np

            row_qdis: dict[str, float] = {}
            for row_name, kws in matrix.items():
                try:
                    rv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
                    re_embs = rv.fit_transform(kws).toarray()
                    re_sims = cosine_similarity(re_embs)
                    rd = [1.0 - float(re_sims[i][j])
                          for i in range(len(kws)) for j in range(i + 1, len(kws))]
                    row_qdis[row_name] = round(float(np.mean(rd)) if rd else 0.0, 3)
                except Exception:
                    row_qdis[row_name] = 0.0

            df_qdi = pd.DataFrame({
                "PICO Row": list(row_qdis.keys()),
                "Diversity Score": list(row_qdis.values()),
            }).set_index("PICO Row")
            st.bar_chart(df_qdi, y="Diversity Score", use_container_width=True, height=220)

        if m1.get("qdi_fig"):
            with st.expander("Distribution chart (pairwise distances)"):
                st.image(m1["qdi_fig"], use_container_width=True)

        st.divider()

        # ── Synonyms + exclusions ─────────────────────────────────────────────
        left, right = st.columns(2)
        with left:
            st.markdown("### Synonym Expansions")
            syns = m1.get("synonyms", {})
            if syns:
                for kw, syn_list in syns.items():
                    st.markdown(f"**{kw}** → " + ", ".join(f"`{s}`" for s in syn_list))
                st.caption(f"{sum(len(v) for v in syns.values())} extra terms added for BM25 matching")
            else:
                st.caption("No synonyms generated (no API key).")

        with right:
            st.markdown("### Exclusion Keywords")
            excl = m1.get("exclusions", [])
            if excl:
                st.markdown("  ".join(f"`{e}`" for e in excl))
                st.caption(f"Topical gate: papers whose title/abstract match these terms are removed before scoring. "
                           f"{gate_removed} paper(s) removed this run.")
            else:
                st.caption("None generated.")

            st.markdown("### Rationale")
            for row, reason in m1.get("rationale", {}).items():
                st.markdown(f"**{row}** — {reason}")


    # =========================================================================
    # TAB 2 — Knowledge Graph
    # =========================================================================
    with tabs[1]:
        st.subheader("Module 2 — Knowledge Graph Expansion")

        ka, kb, kc, kd = st.columns(4)
        ka.metric("CB Score",        f"{cb_val:.3f}")
        kb.metric("Target",          f">= {CB_TARGET}")
        kc.metric("Result",          _pass(cb_val, CB_TARGET))
        kd.metric("New Concepts",    len(m2.get("new_concepts", [])))

        st.divider()

        # Layer bar chart
        st.markdown("### Layer Contributions")
        st.caption("Four independent sources contribute concept weight. CB = new concept weight / total weight.")
        cb_layers = m2.get("cb_layers", {})
        if cb_layers:
            df_layers = pd.DataFrame({
                "Source": list(cb_layers.keys()),
                "Concepts Found": list(cb_layers.values()),
            }).set_index("Source")
            st.bar_chart(df_layers, y="Concepts Found", use_container_width=True, height=200)

        if m2.get("cb_fig"):
            with st.expander("CB cascade chart"):
                st.image(m2["cb_fig"], use_container_width=True)

        st.divider()

        left, right = st.columns(2)

        with left:
            st.markdown("### Top Concepts by Weight")
            concept_detail = m2.get("concept_detail", {})
            new_set = set(m2.get("new_concepts", []))
            if concept_detail:
                rows = sorted(
                    [{"Concept": n, "Weight": round(w, 3), "Source": src, "New": "Yes" if n in new_set else ""}
                     for n, (w, src) in concept_detail.items()],
                    key=lambda x: -x["Weight"],
                )[:50]
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                    height=340,
                    column_config={
                        "Weight": st.column_config.ProgressColumn("Weight", min_value=0, max_value=1, format="%.3f"),
                        "New": st.column_config.TextColumn("New?", width="small"),
                    },
                )

        with right:
            st.markdown("### Retrieved Papers")
            papers_all = m2.get("papers", [])
            st.caption(f"{len(papers_all)} papers retrieved from OpenAlex across {len(m1.get('flat', [])[:15])} keyword queries.")
            if papers_all:
                p_rows = [
                    {
                        "Title": p.title,
                        "Year":  p.year or "—",
                        "Citations": p.cited_by,
                        "Journal": p.journal or "—",
                        "DOI": f"https://doi.org/{p.doi}" if p.doi else "",
                    }
                    for p in sorted(papers_all, key=lambda x: -x.cited_by)
                ]
                st.dataframe(
                    pd.DataFrame(p_rows),
                    use_container_width=True,
                    hide_index=True,
                    height=340,
                    column_config={
                        "Title": st.column_config.TextColumn(width="large"),
                        "Citations": st.column_config.NumberColumn(width="small"),
                        "DOI": st.column_config.LinkColumn("DOI", display_text="View"),
                    },
                )


    # =========================================================================
    # TAB 3 — Relevance
    # =========================================================================
    with tabs[2]:
        st.subheader("Module 3b — Paper Relevance Scoring")

        avg_raw = m3b.get("avg_relevance", 0.0) * 5.0
        ra, rb, rc, rd, re_ = st.columns(5)
        ra.metric("Avg Score",   f"{avg_raw:.2f} / 5")
        rb.metric("Std Dev",     f"{m3b.get('std_relevance', 0.0):.2f}")
        rc.metric("High (>= 4)", len(m3b.get("high_relevance", [])))
        rd.metric("Low  (<= 2)", len(m3b.get("low_relevance", [])))
        re_.metric("R_weighted", f"{m3b.get('r_weighted', 0.0):.3f}",
                   help="Citation-weighted mean relevance — high-impact papers weighted by log(citations+1)")

        st.divider()

        scored = m3b.get("scored_papers", [])
        if scored:
            # Score distribution bar chart (native)
            st.markdown("### Score Distribution")
            score_counts = {i: 0 for i in range(1, 6)}
            for p in scored:
                score_counts[p.relevance_score] = score_counts.get(p.relevance_score, 0) + 1
            df_dist = pd.DataFrame({
                "Score": [f"{i}/5" for i in range(1, 6)],
                "Papers": [score_counts[i] for i in range(1, 6)],
            }).set_index("Score")
            st.bar_chart(df_dist, y="Papers", use_container_width=True, height=180)

            st.divider()

            # Full paper table with inline reasons
            st.markdown("### Papers — Relevance Scores & Reasoning")
            st.caption(
                "Sorted by score descending. Reason column shows the AI's justification "
                "or keyword-overlap rationale for rule-based scoring."
            )

            min_score = st.select_slider(
                "Show papers with score >=",
                options=[1, 2, 3, 4, 5],
                value=1,
            )

            rel_rows = []
            for p in sorted(scored, key=lambda x: -x.relevance_score):
                if p.relevance_score < min_score:
                    continue
                doi_url = f"https://doi.org/{p.doi}" if p.doi else ""
                rel_rows.append({
                    "Score":   p.relevance_score,
                    "Title":   p.title,
                    "Year":    p.year or "—",
                    "Journal": p.journal or "—",
                    "Citations": p.cited_by,
                    "Reason":  p.relevance_reason or "Rule-based (keyword overlap)",
                    "DOI":     doi_url,
                })

            st.caption(f"{len(rel_rows)} of {len(scored)} papers shown")
            st.dataframe(
                pd.DataFrame(rel_rows),
                use_container_width=True,
                hide_index=True,
                height=400,
                column_config={
                    "Score":   st.column_config.ProgressColumn("Score", min_value=1, max_value=5, format="%d/5"),
                    "Title":   st.column_config.TextColumn("Title", width="large"),
                    "Reason":  st.column_config.TextColumn("Reason", width="large"),
                    "Citations": st.column_config.NumberColumn(width="small"),
                    "DOI":     st.column_config.LinkColumn("DOI", display_text="View"),
                },
            )

        if m3b.get("rel_fig"):
            with st.expander("Relevance vs Citations scatter"):
                st.image(m3b["rel_fig"], use_container_width=True)


    # =========================================================================
    # TAB 4 — Retrieval
    # =========================================================================
    with tabs[3]:
        st.subheader("Module 3 — Hybrid Retrieval + MMR")

        ta, tb, tc_col, td_col = st.columns(4)
        ta.metric("Papers selected", len(ranked))
        tb.metric("BM25 weight",     "0.40")
        tc_col.metric("SBERT weight","0.60")
        td_col.metric("MMR lambda",  "0.70")

        encoder = _pipeline.SBERT_MODEL_NAME
        st.info(f"Method: {m3.get('method', 'N/A')}  |  Encoder: `{encoder}`")
        st.divider()

        if ranked:
            # BM25 vs SBERT scatter chart
            st.markdown("### BM25 vs SBERT Score Scatter")
            st.caption("Each dot is a paper. Dots top-right = good keyword AND semantic match.")
            scatter_df = pd.DataFrame({
                "BM25":  [p.bm25_score for p in ranked],
                "SBERT": [p.sbert_score for p in ranked],
            })
            st.scatter_chart(scatter_df, x="BM25", y="SBERT", use_container_width=True, height=280)

            st.divider()

            # Hybrid score slider filter
            min_h = st.slider("Minimum hybrid score", 0.0, 1.0, 0.0, 0.05)
            filtered = [p for p in ranked if p.screen_score >= min_h]

            data = []
            for p in filtered:
                doi_url = f"https://doi.org/{p.doi}" if p.doi else ""
                data.append({
                    "Rank":     p.mmr_rank,
                    "Title":    p.title,
                    "Year":     p.year or "—",
                    "Citations": p.cited_by,
                    "BM25":     round(p.bm25_score, 3),
                    "SBERT":    round(p.sbert_score, 3),
                    "Hybrid":   round(p.screen_score, 3),
                    "Journal":  p.journal or "—",
                    "DOI":      doi_url,
                })

            st.caption(f"Showing {len(data)} of {len(ranked)} papers")
            st.dataframe(
                pd.DataFrame(data),
                use_container_width=True,
                hide_index=True,
                height=380,
                column_config={
                    "BM25":   st.column_config.ProgressColumn("BM25",   min_value=0, max_value=1, format="%.3f"),
                    "SBERT":  st.column_config.ProgressColumn("SBERT",  min_value=0, max_value=1, format="%.3f"),
                    "Hybrid": st.column_config.ProgressColumn("Hybrid", min_value=0, max_value=1, format="%.3f"),
                    "Title":  st.column_config.TextColumn("Title", width="large"),
                    "DOI":    st.column_config.LinkColumn("DOI", display_text="View"),
                },
            )

            # Abstract preview
            st.divider()
            st.markdown("### Abstract Preview")
            pick_list = [f"[{p.mmr_rank}] {p.title[:80]}" for p in filtered[:30]]
            chosen = st.selectbox("Select paper to preview", ["— pick one —"] + pick_list)
            if chosen != "— pick one —":
                rank_n = int(chosen.split("]")[0].replace("[", ""))
                pp = next((p for p in ranked if p.mmr_rank == rank_n), None)
                if pp:
                    col_i, col_ii = st.columns([3, 1])
                    with col_i:
                        st.markdown(f"**{pp.title}**")
                        st.markdown(pp.abstract)
                    with col_ii:
                        st.metric("BM25",   round(pp.bm25_score, 3))
                        st.metric("SBERT",  round(pp.sbert_score, 3))
                        st.metric("Hybrid", round(pp.screen_score, 3))
                        st.metric("Citations", pp.cited_by)
                        if pp.doi:
                            st.markdown(f"[Open DOI](https://doi.org/{pp.doi})")


    # =========================================================================
    # TAB 5 — Clusters
    # =========================================================================
    with tabs[4]:
        st.subheader("Module 4 — BERTopic Clustering")

        ca, cb2, cc, cd = st.columns(4)
        ca.metric("Optimal k",    m4.get("k", "N/A"))
        cb2.metric("TC (NPMI)",   f"{tc:.3f}  {_pass(tc, TC_TARGET)}")
        cc.metric("TD",           f"{td:.3f}  {_pass(td, TD_TARGET)}")
        cd.metric("Papers",       len(ranked))

        st.divider()

        # Cluster size bar chart
        clusters = m4.get("clusters", {})
        if clusters and ranked:
            st.markdown("### Cluster Sizes")
            cluster_sizes = {
                f"C{cid}": sum(1 for p in ranked if p.cluster_id == cid)
                for cid in clusters
            }
            df_cs = pd.DataFrame({
                "Cluster": list(cluster_sizes.keys()),
                "Papers":  list(cluster_sizes.values()),
            }).set_index("Cluster")
            st.bar_chart(df_cs, y="Papers", use_container_width=True, height=200)

            st.divider()

            st.markdown("### Cluster Explorer")
            st.caption("Expand any cluster to see its papers and top terms.")
            for cid, kws in clusters.items():
                papers_in = sorted(
                    [p for p in ranked if p.cluster_id == cid],
                    key=lambda x: -x.screen_score,
                )
                label = f"Cluster {cid} — {len(papers_in)} papers — top terms: {', '.join(kws[:5])}"
                with st.expander(label):
                    st.markdown("**Top terms:** " + "  ".join(f"`{k}`" for k in kws[:10]))
                    st.divider()
                    c_rows = []
                    for p in papers_in:
                        doi_url = f"https://doi.org/{p.doi}" if p.doi else ""
                        c_rows.append({
                            "Title":    p.title,
                            "Year":     p.year or "—",
                            "Citations": p.cited_by,
                            "Hybrid":   round(p.screen_score, 3),
                            "Decision": "Include" if p.decision == "include" else ("Exclude" if p.decision else "—"),
                            "DOI":      doi_url,
                        })
                    st.dataframe(
                        pd.DataFrame(c_rows),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Hybrid": st.column_config.ProgressColumn("Hybrid", min_value=0, max_value=1, format="%.3f"),
                            "Title":  st.column_config.TextColumn("Title", width="large"),
                            "DOI":    st.column_config.LinkColumn("DOI", display_text="View"),
                        },
                    )

        if m4.get("cluster_fig"):
            with st.expander("Silhouette curve chart"):
                st.image(m4["cluster_fig"], use_container_width=True)


    # =========================================================================
    # TAB 6 — Screening
    # =========================================================================
    with tabs[5]:
        st.subheader("Module 5 — Quality-Aware Screening")

        wss_d = m5.get("wss_detail", {})
        sa, sb, sc, sd, se = st.columns(5)
        sa.metric("Included",     len(included))
        sb.metric("Excluded",     len(excluded))
        sc.metric("WSS@95",       f"{wss:.3f}")
        sd.metric("Result",       _pass(wss, WSS95_TARGET))
        se.metric("Papers saved", wss_d.get("papers_saved", 0))

        st.divider()

        # Include vs Exclude bar
        st.markdown("### Decision Breakdown")
        df_dec = pd.DataFrame({
            "Decision": ["Included", "Excluded"],
            "Count":    [len(included), len(excluded)],
        }).set_index("Decision")
        st.bar_chart(df_dec, y="Count", use_container_width=True, height=180)

        st.divider()

        # Full decisions table with filter
        decisions = m5.get("decisions", [])
        if decisions:
            st.markdown("### Per-Paper Decisions")
            dec_filter = st.radio("Show", ["All", "Included", "Excluded"], horizontal=True)

            dec_rows = []
            for p, dec, conf in decisions:
                if dec_filter == "Included" and dec != "include":
                    continue
                if dec_filter == "Excluded" and dec == "include":
                    continue
                doi_url = f"https://doi.org/{p.doi}" if p.doi else ""
                dec_rows.append({
                    "Decision":  "Include" if dec == "include" else "Exclude",
                    "Title":     p.title,
                    "Year":      p.year or "—",
                    "Journal":   p.journal or "—",
                    "Citations": p.cited_by,
                    "Quality":   round(p.quality_score, 3),
                    "Relevance": f"{p.relevance_score}/5",
                    "Rationale": p.rationale or "—",
                    "DOI":       doi_url,
                })

            st.caption(f"{len(dec_rows)} papers")
            st.dataframe(
                pd.DataFrame(dec_rows),
                use_container_width=True,
                hide_index=True,
                height=400,
                column_config={
                    "Quality":   st.column_config.ProgressColumn("Quality", min_value=0, max_value=1, format="%.3f"),
                    "Title":     st.column_config.TextColumn("Title", width="large"),
                    "Rationale": st.column_config.TextColumn("Rationale", width="large"),
                    "DOI":       st.column_config.LinkColumn("DOI", display_text="View"),
                },
            )

        if m5.get("screen_fig"):
            with st.expander("Screening charts (quality distribution & WSS curve)"):
                st.image(m5["screen_fig"], use_container_width=True)


    # =========================================================================
    # TAB 7 — Included Papers (interactive selection)
    # =========================================================================
    with tabs[6]:
        st.subheader(f"Included Papers — {len(included)}")

        if not included:
            st.warning("No papers included. Try a broader topic or looser criteria.")
        else:
            rows = []
            for i, p in enumerate(included, 1):
                doi_url = f"https://doi.org/{p.doi.removeprefix('https://doi.org/').removeprefix('http://doi.org/')}" if p.doi else ""
                rows.append({
                    "Select":    True,
                    "#":         i,
                    "Title":     p.title,
                    "Year":      p.year or "—",
                    "Journal":   p.journal or "—",
                    "Citations": p.cited_by,
                    "Quality":   round(p.quality_score, 3),
                    "Relevance": f"{p.relevance_score}/5",
                    "Cluster":   p.cluster_id,
                    "DOI":       p.doi or "—",
                    "DOI Link":  doi_url,
                })
            df_edit = pd.DataFrame(rows)

            sc1, sc2, _ = st.columns([1, 1, 5])
            if sc1.button("Select All"):
                st.session_state["_sel_all"] = True
            if sc2.button("Deselect All"):
                st.session_state["_sel_all"] = False
            if "_sel_all" in st.session_state:
                df_edit["Select"] = st.session_state["_sel_all"]

            edited = st.data_editor(
                df_edit,
                column_config={
                    "Select":    st.column_config.CheckboxColumn("Select", default=True, width="small"),
                    "#":         st.column_config.NumberColumn("#", width="small"),
                    "Title":     st.column_config.TextColumn("Title", width="large"),
                    "Quality":   st.column_config.ProgressColumn("Quality", min_value=0, max_value=1, format="%.3f"),
                    "Citations": st.column_config.NumberColumn(width="small"),
                    "DOI Link":  st.column_config.LinkColumn("Open DOI", display_text="View"),
                },
                disabled=["#", "Title", "Year", "Journal", "Citations", "Quality",
                          "Relevance", "Cluster", "DOI", "DOI Link"],
                hide_index=True,
                use_container_width=True,
                height=400,
                key="inc_table",
            )

            sel_idx   = edited.index[edited["Select"] == True].tolist()
            sel_paps  = [included[i] for i in sel_idx]
            n_sel     = len(sel_paps)
            st.caption(f"{n_sel} of {len(included)} selected")

            # Abstract preview for selected
            if n_sel:
                with st.expander(f"Preview selected papers ({n_sel})"):
                    for p in sel_paps:
                        doi_link = f"[{p.doi}](https://doi.org/{p.doi})" if p.doi else "No DOI"
                        authors_str = ", ".join(a.get("name", "") for a in (p.authors or [])[:3])
                        if len(p.authors or []) > 3:
                            authors_str += " et al."
                        st.markdown(f"#### {p.title}")
                        m_a, m_b, m_c, m_d = st.columns(4)
                        m_a.markdown(f"**Year:** {p.year or 'N/A'}")
                        m_b.markdown(f"**Citations:** {p.cited_by}")
                        m_c.markdown(f"**Quality:** {p.quality_score:.3f}")
                        m_d.markdown(f"**Relevance:** {p.relevance_score}/5")
                        st.markdown(f"**Authors:** {authors_str or 'N/A'}  |  **Journal:** {p.journal or 'N/A'}  |  **DOI:** {doi_link}")
                        if p.abstract:
                            abst = p.abstract
                            st.markdown(f"**Abstract:** {abst[:700]}{'…' if len(abst) > 700 else ''}")
                        if p.rationale:
                            st.caption(f"Screening: {p.rationale}")
                        st.divider()

            # Downloads
            st.markdown("**Download selected**")
            d1, d2, d3 = st.columns(3)
            sel_df_exp = edited[edited["Select"] == True].drop(columns=["Select", "DOI Link"])

            with d1:
                st.download_button(
                    f"CSV ({n_sel})", sel_df_exp.to_csv(index=False),
                    file_name="selected_papers.csv", mime="text/csv",
                    use_container_width=True, disabled=n_sel == 0,
                )
            with d2:
                jexp = json.dumps([{
                    "title": p.title, "year": p.year, "journal": p.journal,
                    "doi": p.doi, "doi_url": f"https://doi.org/{p.doi}" if p.doi else None,
                    "cited_by": p.cited_by, "quality_score": round(p.quality_score, 4),
                    "relevance_score": p.relevance_score, "cluster_id": p.cluster_id,
                    "rationale": p.rationale, "abstract": (p.abstract or "")[:800], "authors": p.authors,
                } for p in sel_paps], indent=2)
                st.download_button(
                    f"JSON ({n_sel})", jexp,
                    file_name="selected_papers.json", mime="application/json",
                    use_container_width=True, disabled=n_sel == 0,
                )
            with d3:
                bib = []
                for i, p in enumerate(sel_paps, 1):
                    auth = ", ".join(a.get("name", "") for a in (p.authors or [])[:3])
                    if len(p.authors or []) > 3:
                        auth += " et al."
                    doi_s = f" https://doi.org/{p.doi}" if p.doi else ""
                    bib.append(f'[{i}] {auth or "Unknown"}. "{p.title}". {p.journal or "N/A"}, {p.year or "N/A"}.{doi_s}')
                st.download_button(
                    f"Bibliography ({n_sel})", "\n\n".join(bib),
                    file_name="bibliography.txt", mime="text/plain",
                    use_container_width=True, disabled=n_sel == 0,
                )


    # =========================================================================
    # TAB 8 — All Ranked Papers
    # =========================================================================
    with tabs[7]:
        st.subheader(f"All Ranked Papers — {len(ranked)}")

        if ranked:
            # Quick stats
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Total ranked", len(ranked))
            r2.metric("Included",     len(included))
            r3.metric("Excluded",     len(excluded))
            r4.metric("Avg hybrid",   f"{sum(p.screen_score for p in ranked)/len(ranked):.3f}")

            st.divider()

            all_rows = []
            for p in ranked:
                doi_url = f"https://doi.org/{p.doi}" if p.doi else ""
                all_rows.append({
                    "Rank":      p.mmr_rank,
                    "Decision":  "Include" if p.decision == "include" else ("Exclude" if p.decision else "—"),
                    "Title":     p.title,
                    "Year":      p.year or "—",
                    "Journal":   p.journal or "—",
                    "Citations": p.cited_by,
                    "Quality":   round(p.quality_score, 3),
                    "Relevance": f"{p.relevance_score}/5",
                    "BM25":      round(p.bm25_score, 3),
                    "SBERT":     round(p.sbert_score, 3),
                    "Hybrid":    round(p.screen_score, 3),
                    "Cluster":   p.cluster_id,
                    "DOI":       doi_url,
                })

            st.dataframe(
                pd.DataFrame(all_rows),
                use_container_width=True,
                hide_index=True,
                height=500,
                column_config={
                    "BM25":   st.column_config.ProgressColumn("BM25",   min_value=0, max_value=1, format="%.3f"),
                    "SBERT":  st.column_config.ProgressColumn("SBERT",  min_value=0, max_value=1, format="%.3f"),
                    "Hybrid": st.column_config.ProgressColumn("Hybrid", min_value=0, max_value=1, format="%.3f"),
                    "Quality":st.column_config.ProgressColumn("Quality",min_value=0, max_value=1, format="%.3f"),
                    "Title":  st.column_config.TextColumn("Title", width="large"),
                    "DOI":    st.column_config.LinkColumn("DOI", display_text="View"),
                },
            )
        else:
            st.info("No ranked papers yet.")
