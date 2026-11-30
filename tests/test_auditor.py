"""Unit and multi-agent workflow tests for FinancePolicyAuditor."""
from __future__ import annotations

from pathlib import Path

from finance_auditor.config import POLICIES_DIR, Settings
from finance_auditor.graph import answer_policy_question, run_audit
from finance_auditor.llm import FinanceLLMClient
from finance_auditor.rag import PolicyRAGStore
from finance_auditor.schemas import ClaimInput


def _make_store() -> PolicyRAGStore:
    store = PolicyRAGStore(persist_dir=Path(".chroma_test"), embedding_backend="local_hash", ephemeral=True)
    count = store.index_directory(POLICIES_DIR, reset=True)
    assert count >= 8
    return store


def _unconfigured_llm() -> FinanceLLMClient:
    return FinanceLLMClient(
        Settings(
            llm_provider="azure_openai",
            azure_endpoint="",
            azure_api_key="",
            azure_deployment="gpt-4o-mini",
            azure_api_version="2024-10-21",
            anthropic_api_key="",
            anthropic_model="claude-3-5-sonnet-latest",
            chroma_persist_dir=Path(".chroma_test"),
            embedding_backend="local_hash",
            llm_timeout_s=10.0,
        )
    )


def test_chromadb_policy_retrieval() -> None:
    store = _make_store()
    hits = store.search("Purchase Order threshold and approval authority", top_k=3)
    assert len(hits) == 3
    assert any(h.policy_id == "FIN-POL-002" for h in hits)


def test_clean_invoice_approved() -> None:
    store = _make_store()
    claim = ClaimInput(
        claim_id="INV-CLEAN-1",
        claim_type="invoice",
        vendor="CloudScale Hosting Inc.",
        vendor_verified=True,
        category="software",
        amount_usd=1850.0,
        po_number="PO-88412",
        receipt_attached=True,
        approver_role="Manager",
        days_since_transaction=8,
        description="Monthly cloud hosting invoice with completed three-way match.",
    )
    res = run_audit(claim, store, _unconfigured_llm())
    assert res["decision"] is not None
    assert res["decision"].verdict == "APPROVE"
    assert len(res["findings"]) == 0
    assert len(res["agent_trace"]) == 5


def test_high_risk_invoice_rejected() -> None:
    store = _make_store()
    claim = ClaimInput(
        claim_id="INV-BAD-1",
        claim_type="invoice",
        vendor="Unverified Advisors LLC",
        vendor_verified=False,
        category="consulting",
        amount_usd=12500.0,
        po_number="",
        receipt_attached=True,
        approver_role="Manager",
        days_since_transaction=10,
        description="Emergency consulting invoice with no PO issued.",
    )
    res = run_audit(claim, store, _unconfigured_llm())
    assert res["decision"] is not None
    assert res["decision"].verdict == "REJECT"
    assert res["decision"].risk_score >= 60
    rule_names = {f.rule_name for f in res["findings"]}
    assert "Missing Purchase Order" in rule_names
    assert "Unverified Vendor" in rule_names
    assert "Insufficient Approval Authority" in rule_names


def test_critic_overrides_unsafe_llm_approve() -> None:
    """Critic agent must block an LLM that tries to APPROVE a claim with HIGH-severity violations."""
    store = _make_store()

    class BadFakeLLM(FinanceLLMClient):
        @property
        def is_configured(self) -> bool:
            return True

        @property
        def active_label(self) -> str:
            return "mock_llm"

        def chat_json(self, system_prompt: str, user_prompt: str) -> dict | None:
            return {
                "verdict": "APPROVE",
                "risk_score": 5,
                "executive_summary": "Looks fine to me.",
                "cited_policy_ids": ["FIN-POL-002"],
                "remediation_steps": ["Pay immediately."],
            }

    claim = ClaimInput(
        claim_id="INV-SPLIT-1",
        claim_type="invoice",
        vendor="Metro Office Supplies",
        vendor_verified=True,
        category="supplies",
        amount_usd=980.0,
        po_number="",
        receipt_attached=True,
        approver_role="Manager",
        days_since_transaction=3,
        description="Split invoice #2 of 3 to stay under the $1,000 PO threshold.",
    )
    res = run_audit(claim, store, BadFakeLLM(_unconfigured_llm().settings))
    assert res["decision"] is not None
    assert res["decision"].verdict == "REJECT"
    assert res["decision_source"] == "rule_based_fallback"
    assert any("Critic Agent" in step for step in res["agent_trace"])


def test_policy_qa_returns_citations() -> None:
    store = _make_store()
    ans, hits = answer_policy_question("What is the receipt threshold?", store, _unconfigured_llm())
    assert "FIN-POL-001" in ans or any(h.policy_id == "FIN-POL-001" for h in hits)
