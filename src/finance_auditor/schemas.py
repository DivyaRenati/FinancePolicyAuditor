"""Pydantic models for Finance claims, RAG chunks, compliance findings, and audit verdicts."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClaimInput(BaseModel):
    claim_id: str = Field(default="CLAIM-001", min_length=1)
    claim_type: Literal["invoice", "expense"] = "invoice"
    vendor: str = Field(..., min_length=1)
    vendor_verified: bool = True
    category: Literal["travel", "meals", "software", "consulting", "supplies", "other"] = "other"
    amount_usd: float = Field(..., gt=0.0)
    po_number: str = ""
    receipt_attached: bool = True
    approver_role: Literal["None", "Manager", "Director", "VP", "CFO"] = "Manager"
    days_since_transaction: int = Field(default=7, ge=0)
    description: str = Field(..., min_length=3)


class PolicyChunk(BaseModel):
    chunk_id: str
    policy_id: str
    source_file: str
    section: str
    text: str
    distance: float = 0.0


class ComplianceFinding(BaseModel):
    finding_id: str
    rule_name: str
    severity: Literal["LOW", "MEDIUM", "HIGH"]
    details: str
    policy_ref: str


class AuditDecision(BaseModel):
    verdict: Literal["APPROVE", "FLAG_FOR_REVIEW", "REJECT"]
    risk_score: int = Field(..., ge=0, le=100)
    executive_summary: str
    cited_policy_ids: list[str]
    remediation_steps: list[str]
