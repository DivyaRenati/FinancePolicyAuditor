"""Stateful Multi-Agent LangGraph workflow for Finance Policy Auditing.

Agents:
1. intake_agent     -> Builds targeted policy retrieval queries from the claim.
2. policy_rag_agent -> Queries ChromaDB for relevant Finance policy sections.
3. compliance_agent -> Executes deterministic Finance controls mapped to policy IDs.
4. decision_agent   -> Synthesizes verdict & remediation via Azure OpenAI / Anthropic (or rule fallback).
5. critic_agent     -> Verifies verdict grounding & safety; triggers one revision if needed.
"""
from __future__ import annotations

import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .llm import FinanceLLMClient
from .rag import PolicyRAGStore
from .schemas import AuditDecision, ClaimInput, ComplianceFinding, PolicyChunk

APPROVER_RANK = {"None": 0, "Manager": 1, "Director": 2, "VP": 3, "CFO": 4}

DECISION_SYSTEM_PROMPT = (
    "You are a Chief Finance Compliance Auditor reviewing an invoice or expense claim. "
    "Use ONLY the retrieved Finance policy clauses and compliance findings provided. "
    "Return strict JSON with keys:\n"
    "- verdict: one of APPROVE, FLAG_FOR_REVIEW, REJECT\n"
    "- risk_score: integer 0-100\n"
    "- executive_summary: 2-3 sentence summary referencing specific findings\n"
    "- cited_policy_ids: list of policy IDs cited (e.g. ['FIN-POL-001', 'FIN-POL-002'])\n"
    "- remediation_steps: list of 2-5 actionable steps for Accounts Payable or the submitter"
)


class AuditState(TypedDict):
    claim: ClaimInput
    search_queries: list[str]
    retrieved_chunks: list[PolicyChunk]
    findings: list[ComplianceFinding]
    decision: AuditDecision | None
    decision_source: str
    critic_issues: list[str]
    revision_count: int
    agent_trace: list[str]


def _required_approver(amount_usd: float) -> tuple[str, int]:
    if amount_usd > 10000.0:
        return "VP or CFO", APPROVER_RANK["VP"]
    if amount_usd > 2500.0:
        return "Director", APPROVER_RANK["Director"]
    return "Manager", APPROVER_RANK["Manager"]


def evaluate_compliance_rules(claim: ClaimInput) -> list[ComplianceFinding]:
    """Deterministic Finance controls grounded in FIN-POL-001, FIN-POL-002, and FIN-POL-003."""
    findings: list[ComplianceFinding] = []
    desc = claim.description.lower()

    def add(rule: str, severity: str, details: str, policy_ref: str) -> None:
        findings.append(
            ComplianceFinding(
                finding_id=f"F{len(findings) + 1}",
                rule_name=rule,
                severity=severity,  # type: ignore[arg-type]
                details=details,
                policy_ref=policy_ref,
            )
        )

    # FIN-POL-002: Purchase Order threshold for invoices >= $1,000
    if claim.claim_type == "invoice" and claim.amount_usd >= 1000.0 and not claim.po_number.strip():
        add(
            "Missing Purchase Order",
            "HIGH",
            f"Invoice for ${claim.amount_usd:,.2f} meets/exceeds the $1,000.00 PO threshold without a valid PO number.",
            "FIN-POL-002",
        )

    # FIN-POL-002: Delegated approval authority
    req_role, req_rank = _required_approver(claim.amount_usd)
    actual_rank = APPROVER_RANK.get(claim.approver_role, 0)
    if actual_rank < req_rank:
        add(
            "Insufficient Approval Authority",
            "HIGH",
            f"Amount ${claim.amount_usd:,.2f} requires {req_role} approval, but current approver is '{claim.approver_role}'.",
            "FIN-POL-002",
        )

    # FIN-POL-002: Split invoicing / threshold circumvention red flag
    if any(k in desc for k in ("split invoice", "split po", "stay under", "below threshold", "split order")):
        add(
            "Potential Split Invoicing",
            "HIGH",
            "Description indicates possible split invoicing to bypass PO or approval thresholds.",
            "FIN-POL-002",
        )

    # FIN-POL-003: Unverified vendor hold
    if not claim.vendor_verified:
        add(
            "Unverified Vendor",
            "HIGH",
            f"Vendor '{claim.vendor}' is not verified in the Approved Vendor Master list.",
            "FIN-POL-003",
        )

    # FIN-POL-003: Consulting/software > $5,000 dual sign-off
    if claim.category in {"consulting", "software"} and claim.amount_usd > 5000.0:
        add(
            "High-Risk Category Dual Sign-Off",
            "MEDIUM",
            f"{claim.category.title()} spend of ${claim.amount_usd:,.2f} exceeds $5,000.00 and requires IT/Legal + Finance SOW review.",
            "FIN-POL-003",
        )

    # FIN-POL-001: Receipt requirement >= $25
    if claim.amount_usd >= 25.0 and not claim.receipt_attached:
        add(
            "Missing Itemized Receipt",
            "HIGH",
            f"Expense/invoice of ${claim.amount_usd:,.2f} is >= $25.00 with no itemized receipt attached.",
            "FIN-POL-001",
        )

    # FIN-POL-001: Submission deadline (30 / 60 days)
    if claim.days_since_transaction > 60:
        add(
            "Expired Submission Window",
            "HIGH",
            f"Submitted {claim.days_since_transaction} days after transaction (> 60-day CFO exception limit).",
            "FIN-POL-001",
        )
    elif claim.days_since_transaction > 30:
        add(
            "Late Submission",
            "MEDIUM",
            f"Submitted {claim.days_since_transaction} days after transaction (31-60 day window requires Manager justification).",
            "FIN-POL-001",
        )

    # FIN-POL-001: Travel & entertainment content checks
    if "business class" in desc and any(k in desc for k in ("domestic", "3-hour", "2-hour", "4-hour", "short")):
        add(
            "Unauthorized Business Class Airfare",
            "HIGH",
            "Business class flight under 6 hours violates economy-class airfare policy.",
            "FIN-POL-001",
        )
    if "alcohol" in desc:
        add(
            "Alcohol Reimbursement Check",
            "MEDIUM",
            "Claim mentions alcohol; verify alcohol spend does not exceed $30.00 per person.",
            "FIN-POL-001",
        )

    return findings


def _deterministic_decision(
    claim: ClaimInput,
    findings: list[ComplianceFinding],
    chunks: list[PolicyChunk],
) -> AuditDecision:
    high_cnt = sum(1 for f in findings if f.severity == "HIGH")
    med_cnt = sum(1 for f in findings if f.severity == "MEDIUM")
    risk_score = min(100, high_cnt * 32 + med_cnt * 15) if findings else 8

    if high_cnt >= 2 or any("Split Invoicing" in f.rule_name for f in findings):
        verdict = "REJECT"
    elif high_cnt == 1 or med_cnt >= 1:
        verdict = "FLAG_FOR_REVIEW"
    else:
        verdict = "APPROVE"

    cited = sorted({f.policy_ref for f in findings} or {c.policy_id for c in chunks[:2]})
    if not findings:
        summary = (
            f"Claim {claim.claim_id} (${claim.amount_usd:,.2f} to {claim.vendor}) passed all automated "
            "Finance compliance controls and aligns with retrieved policy requirements."
        )
        steps = [
            "Proceed with standard Accounts Payable processing under Net 30 terms.",
            "Archive audit log and policy citations for compliance recordkeeping.",
        ]
    else:
        top_rules = ", ".join(f.rule_name for f in findings[:3])
        summary = (
            f"Claim {claim.claim_id} (${claim.amount_usd:,.2f} to {claim.vendor}) triggered "
            f"{len(findings)} compliance finding(s) ({high_cnt} HIGH, {med_cnt} MEDIUM): {top_rules}."
        )
        steps = [f"[{f.policy_ref}] Resolve '{f.rule_name}': {f.details}" for f in findings]

    return AuditDecision(
        verdict=verdict,  # type: ignore[arg-type]
        risk_score=risk_score,
        executive_summary=summary,
        cited_policy_ids=cited,
        remediation_steps=steps,
    )


def build_audit_graph(rag_store: PolicyRAGStore, llm_client: FinanceLLMClient):
    """Compile the 5-agent stateful LangGraph workflow."""

    def intake_agent(state: AuditState) -> dict:
        c = state["claim"]
        queries = [
            f"{c.claim_type} {c.category} {c.description}",
            f"approval authority threshold {c.approver_role} purchase order",
        ]
        if not c.vendor_verified or c.category in {"consulting", "software"}:
            queries.append("approved vendor onboarding KYC consulting software sign-off")
        if c.claim_type == "expense" or not c.receipt_attached or c.days_since_transaction > 30:
            queries.append("receipt requirement submission deadline meals travel airfare")

        return {
            "search_queries": queries,
            "agent_trace": state["agent_trace"] + [
                f"Intake Agent: normalized {c.claim_id} (${c.amount_usd:,.2f}, {c.category}) and generated {len(queries)} RAG queries."
            ],
        }

    def policy_rag_agent(state: AuditState) -> dict:
        seen: dict[str, PolicyChunk] = {}
        for q in state["search_queries"]:
            for chunk in rag_store.search(q, top_k=3):
                if chunk.chunk_id not in seen or chunk.distance < seen[chunk.chunk_id].distance:
                    seen[chunk.chunk_id] = chunk
        ranked = sorted(seen.values(), key=lambda x: x.distance)[:5]
        return {
            "retrieved_chunks": ranked,
            "agent_trace": state["agent_trace"] + [
                f"Policy RAG Agent: retrieved {len(ranked)} unique policy clauses from ChromaDB."
            ],
        }

    def compliance_agent(state: AuditState) -> dict:
        findings = evaluate_compliance_rules(state["claim"])
        return {
            "findings": findings,
            "agent_trace": state["agent_trace"] + [
                f"Compliance Agent: identified {len(findings)} rule finding(s)."
            ],
        }

    def decision_agent(state: AuditState) -> dict:
        claim = state["claim"]
        findings = state["findings"]
        chunks = state["retrieved_chunks"]
        fallback = _deterministic_decision(claim, findings, chunks)

        use_llm = llm_client.is_configured and state["revision_count"] < 2
        if not use_llm:
            return {
                "decision": fallback,
                "decision_source": "rule_based_fallback",
                "agent_trace": state["agent_trace"] + [
                    f"Decision Agent: produced {fallback.verdict} (risk {fallback.risk_score}/100) via deterministic rules."
                ],
            }

        payload = {
            "claim": claim.model_dump(),
            "compliance_findings": [f.model_dump() for f in findings],
            "retrieved_policies": [
                {"policy_id": c.policy_id, "section": c.section, "text": c.text} for c in chunks
            ],
            "critic_feedback": state["critic_issues"],
        }
        raw = llm_client.chat_json(DECISION_SYSTEM_PROMPT, json.dumps(payload, indent=2))
        if raw:
            try:
                parsed = AuditDecision.model_validate(raw)
                return {
                    "decision": parsed,
                    "decision_source": llm_client.active_label,
                    "agent_trace": state["agent_trace"] + [
                        f"Decision Agent: produced {parsed.verdict} (risk {parsed.risk_score}/100) via {llm_client.active_label}."
                    ],
                }
            except ValueError:
                pass

        return {
            "decision": fallback,
            "decision_source": "rule_based_fallback",
            "agent_trace": state["agent_trace"] + [
                f"Decision Agent: LLM output invalid/unavailable; used deterministic verdict {fallback.verdict}."
            ],
        }

    def critic_agent(state: AuditState) -> dict:
        decision = state["decision"]
        findings = state["findings"]
        valid_policies = {c.policy_id for c in state["retrieved_chunks"]} | {f.policy_ref for f in findings}
        issues: list[str] = []

        assert decision is not None
        has_high = any(f.severity == "HIGH" for f in findings)
        if has_high and decision.verdict == "APPROVE":
            issues.append("Cannot APPROVE a claim that has one or more HIGH-severity compliance violations.")
        if not decision.cited_policy_ids:
            issues.append("Decision must cite at least one policy ID.")
        elif any(pid not in valid_policies for pid in decision.cited_policy_ids):
            issues.append(f"Cited policy IDs must come from {sorted(valid_policies)}.")

        if issues and state["decision_source"] != "rule_based_fallback" and state["revision_count"] < 1:
            return {
                "critic_issues": issues,
                "revision_count": state["revision_count"] + 1,
                "agent_trace": state["agent_trace"] + [
                    f"Critic Agent: flagged {len(issues)} issue(s); requesting revision from Decision Agent."
                ],
            }

        if issues:
            # Enforce safe deterministic verdict if LLM still fails critic check
            safe = _deterministic_decision(state["claim"], findings, state["retrieved_chunks"])
            return {
                "decision": safe,
                "decision_source": "rule_based_fallback",
                "critic_issues": issues,
                "agent_trace": state["agent_trace"] + [
                    f"Critic Agent: enforced deterministic verdict {safe.verdict} after unresolved issue(s)."
                ],
            }

        return {
            "critic_issues": [],
            "agent_trace": state["agent_trace"] + ["Critic Agent: verified grounding and policy compliance (PASSED)."],
        }

    def route_after_critic(state: AuditState) -> str:
        if state["critic_issues"] and state["decision_source"] != "rule_based_fallback":
            return "revise"
        return "done"

    graph = StateGraph(AuditState)
    graph.add_node("intake_agent", intake_agent)
    graph.add_node("policy_rag_agent", policy_rag_agent)
    graph.add_node("compliance_agent", compliance_agent)
    graph.add_node("decision_agent", decision_agent)
    graph.add_node("critic_agent", critic_agent)

    graph.add_edge(START, "intake_agent")
    graph.add_edge("intake_agent", "policy_rag_agent")
    graph.add_edge("policy_rag_agent", "compliance_agent")
    graph.add_edge("compliance_agent", "decision_agent")
    graph.add_edge("decision_agent", "critic_agent")
    graph.add_conditional_edges(
        "critic_agent",
        route_after_critic,
        {"revise": "decision_agent", "done": END},
    )
    return graph.compile()


def run_audit(claim: ClaimInput, rag_store: PolicyRAGStore, llm_client: FinanceLLMClient) -> AuditState:
    app = build_audit_graph(rag_store, llm_client)
    initial: AuditState = {
        "claim": claim,
        "search_queries": [],
        "retrieved_chunks": [],
        "findings": [],
        "decision": None,
        "decision_source": "",
        "critic_issues": [],
        "revision_count": 0,
        "agent_trace": [],
    }
    return app.invoke(initial)


def answer_policy_question(
    question: str,
    rag_store: PolicyRAGStore,
    llm_client: FinanceLLMClient,
) -> tuple[str, list[PolicyChunk]]:
    """Direct RAG Q&A over the indexed Finance policies."""
    chunks = rag_store.search(question, top_k=4)
    if not chunks:
        return "No Finance policy documents are indexed yet.", []

    context = "\n\n".join(f"[{c.policy_id} - {c.section}]\n{c.text}" for c in chunks)
    system = (
        "You are a helpful Finance Policy Assistant. Answer the user's question accurately using ONLY "
        "the provided policy excerpts. Always cite the Policy ID (e.g. FIN-POL-001)."
    )
    llm_answer = llm_client.chat_text(system, f"Question: {question}\n\nPolicy Excerpts:\n{context}")
    if llm_answer:
        return llm_answer, chunks

    top = chunks[0]
    fallback = (
        f"**Top matching policy ({top.policy_id} — {top.section}):**\n\n{top.text}\n\n"
        "*(Tip: Configure Azure OpenAI or Anthropic in `.env` for synthesized natural-language answers.)*"
    )
    return fallback, chunks
