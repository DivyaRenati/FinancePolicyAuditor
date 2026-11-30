"""Streamlit Web UI for the RAG-Based Multi-Agent Finance Policy Auditor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# Ensure src/ is importable when launched via `streamlit run app.py`
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finance_auditor.config import POLICIES_DIR, SAMPLE_CLAIMS_PATH, get_settings
from finance_auditor.graph import answer_policy_question, run_audit
from finance_auditor.llm import FinanceLLMClient
from finance_auditor.rag import PolicyRAGStore
from finance_auditor.schemas import ClaimInput

st.set_page_config(page_title="Finance Policy Auditor (Multi-Agent RAG)", page_icon="💼", layout="wide")


@st.cache_resource
def get_services() -> tuple[PolicyRAGStore, FinanceLLMClient]:
    settings = get_settings()
    store = PolicyRAGStore(
        persist_dir=settings.chroma_persist_dir,
        embedding_backend=settings.embedding_backend,
    )
    if store.count() == 0:
        store.index_directory(POLICIES_DIR)
    return store, FinanceLLMClient(settings)


def load_sample_claims() -> list[dict]:
    if SAMPLE_CLAIMS_PATH.exists():
        return json.loads(SAMPLE_CLAIMS_PATH.read_text(encoding="utf-8"))
    return []


rag_store, llm_client = get_services()

# --- Sidebar ---
with st.sidebar:
    st.title("💼 Finance Auditor")
    st.caption("LangGraph Multi-Agent RAG + ChromaDB")

    st.subheader("System Status")
    st.info(f"**LLM Mode:** `{llm_client.active_label}`")
    st.success(f"**ChromaDB Indexed Clauses:** {rag_store.count()}")

    st.divider()
    st.subheader("Upload New Policy")
    uploaded = st.file_uploader("Add `.md` or `.txt` policy file", type=["md", "txt"])
    if uploaded is not None:
        dest = POLICIES_DIR / uploaded.name
        dest.write_bytes(uploaded.getvalue())
        indexed = rag_store.index_directory(POLICIES_DIR, reset=True)
        st.success(f"Saved `{uploaded.name}` and re-indexed {indexed} policy clauses.")

    if st.button("Re-index Policy Knowledge Base", use_container_width=True):
        indexed = rag_store.index_directory(POLICIES_DIR, reset=True)
        st.success(f"Re-indexed {indexed} clauses from `data/policies/`.")

st.title("Finance Invoice & Expense Policy Auditor")
st.write(
    "Submit an invoice or expense claim below to run the 5-agent **LangGraph** workflow "
    "(Intake → ChromaDB Policy RAG → Compliance Rules → Decision → Critic Verification)."
)

tab_audit, tab_qa = st.tabs(["Multi-Agent Claim Audit", "Ask Finance Policy Q&A"])

# --- Tab 1: Multi-Agent Audit ---
with tab_audit:
    samples = load_sample_claims()
    sample_names = ["Custom Claim"] + [f"{s['claim_id']} — {s['vendor']} (${s['amount_usd']:,.2f})" for s in samples]
    selected = st.selectbox("Load a sample claim (or choose Custom Claim):", sample_names)
    preset = samples[sample_names.index(selected) - 1] if selected != "Custom Claim" else {}

    with st.form("claim_form"):
        c1, c2, c3 = st.columns(3)
        claim_id = c1.text_input("Claim / Invoice ID", value=preset.get("claim_id", "INV-2026-2001"))
        claim_type = c2.selectbox(
            "Claim Type",
            ["invoice", "expense"],
            index=0 if preset.get("claim_type", "invoice") == "invoice" else 1,
        )
        categories = ["travel", "meals", "software", "consulting", "supplies", "other"]
        cat_default = preset.get("category", "software")
        category = c3.selectbox("Category", categories, index=categories.index(cat_default) if cat_default in categories else 0)

        c4, c5, c6 = st.columns(3)
        vendor = c4.text_input("Vendor Name", value=preset.get("vendor", "CloudScale Hosting Inc."))
        amount_usd = c5.number_input("Amount (USD)", min_value=1.0, value=float(preset.get("amount_usd", 1850.0)), step=50.0)
        po_number = c6.text_input("PO Number (if any)", value=preset.get("po_number", "PO-88412"))

        c7, c8, c9, c10 = st.columns(4)
        approvers = ["None", "Manager", "Director", "VP", "CFO"]
        app_default = preset.get("approver_role", "Manager")
        approver_role = c7.selectbox("Approver Role", approvers, index=approvers.index(app_default) if app_default in approvers else 1)
        days_since = c8.number_input("Days Since Transaction", min_value=0, max_value=365, value=int(preset.get("days_since_transaction", 7)))
        vendor_verified = c9.checkbox("Vendor Verified (Master List)", value=bool(preset.get("vendor_verified", True)))
        receipt_attached = c10.checkbox("Itemized Receipt Attached", value=bool(preset.get("receipt_attached", True)))

        description = st.text_area(
            "Description / Line Items",
            value=preset.get("description", "Monthly cloud hosting invoice with completed three-way match."),
            height=90,
        )
        submitted = st.form_submit_button("Run Multi-Agent Audit", type="primary", use_container_width=True)

    if submitted:
        claim = ClaimInput(
            claim_id=claim_id,
            claim_type=claim_type,
            vendor=vendor,
            vendor_verified=vendor_verified,
            category=category,
            amount_usd=amount_usd,
            po_number=po_number,
            receipt_attached=receipt_attached,
            approver_role=approver_role,
            days_since_transaction=days_since,
            description=description,
        )
        with st.spinner("Running 5-agent LangGraph audit..."):
            result = run_audit(claim, rag_store, llm_client)

        decision = result["decision"]
        assert decision is not None

        m1, m2, m3 = st.columns(3)
        m1.metric("Audit Verdict", decision.verdict)
        m2.metric("Risk Score", f"{decision.risk_score} / 100")
        m3.metric("Compliance Findings", len(result["findings"]))

        if decision.verdict == "APPROVE":
            st.success(f"**Executive Summary:** {decision.executive_summary}")
        elif decision.verdict == "FLAG_FOR_REVIEW":
            st.warning(f"**Executive Summary:** {decision.executive_summary}")
        else:
            st.error(f"**Executive Summary:** {decision.executive_summary}")

        st.caption(f"Decision Engine: `{result['decision_source']}` | Cited Policies: {', '.join(decision.cited_policy_ids)}")

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Compliance Findings")
            if not result["findings"]:
                st.write("No policy violations detected.")
            else:
                for f in result["findings"]:
                    badge = "🔴" if f.severity == "HIGH" else "🟠" if f.severity == "MEDIUM" else "🟡"
                    st.markdown(f"{badge} **{f.rule_name}** (`{f.severity}` · `{f.policy_ref}`)  \n{f.details}")

            st.subheader("Recommended Remediation Steps")
            for step in decision.remediation_steps:
                st.markdown(f"- {step}")

        with col_right:
            st.subheader("Multi-Agent Execution Trace")
            for idx, step in enumerate(result["agent_trace"], start=1):
                st.markdown(f"{idx}. {step}")

            st.subheader("Retrieved Policy Clauses (ChromaDB)")
            for chunk in result["retrieved_chunks"]:
                with st.expander(f"{chunk.policy_id} — {chunk.section} (dist: {chunk.distance})"):
                    st.markdown(chunk.text)
                    st.caption(f"Source: `{chunk.source_file}`")

# --- Tab 2: Direct Policy Q&A ---
with tab_qa:
    st.subheader("Ask the Finance Policy Knowledge Base")
    q = st.text_input(
        "Ask a policy question:",
        placeholder="e.g., What approval level is needed for a $12,000 consulting invoice?",
    )
    if st.button("Search & Answer", type="primary") and q.strip():
        with st.spinner("Searching ChromaDB policies..."):
            answer, hits = answer_policy_question(q, rag_store, llm_client)
        st.markdown(answer)
        st.subheader("Source Clauses")
        for chunk in hits:
            with st.expander(f"{chunk.policy_id} — {chunk.section} (dist: {chunk.distance})"):
                st.markdown(chunk.text)
