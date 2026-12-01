# Finance Invoice & Expense Policy Auditor (Multi-Agent RAG)

A stateful **LangGraph** multi-agent RAG application for the Finance Department using **ChromaDB**, local embeddings, **Azure OpenAI / Anthropic** (with deterministic fallback), and a **Streamlit** web UI.

## Multi-Agent Architecture

```
Invoice / Expense Claim
         │
         ▼
  [1. Intake Agent]        ──► Extracts fields & builds targeted policy queries
         │
         ▼
  [2. Policy RAG Agent]    ──► Retrieves matching clauses from ChromaDB
         │
         ▼
  [3. Compliance Agent]    ──► Runs Finance controls (PO, approval tier, vendor, receipts, split-PO)
         │
         ▼
  [4. Decision Agent]      ──► Synthesizes verdict & remediation (Azure OpenAI / Anthropic / fallback)
         │
         ▼
  [5. Critic Agent]        ──► Verifies citations & blocks unsafe APPROVE on HIGH violations (self-corrects)
```

## Inputs and outputs

**Input** (`ClaimInput`, entered in the Streamlit UI; examples in `data/sample_claims.json`): required `vendor`, `amount_usd`, `description`. Optional: `claim_id`, `claim_type` (invoice or expense), `vendor_verified`, `category`, `po_number`, `receipt_attached`, `approver_role`, `days_since_transaction`. Policies are read from `data/policies/*.md`.

**Output** (`AuditDecision`): `verdict` (APPROVE, FLAG_FOR_REVIEW or REJECT), `risk_score` 0-100, executive summary, cited policy ids, remediation steps, and the compliance findings with severity.

## Setup

```powershell
cd "c:\Users\renati.divya\OneDrive - Subex Limited\Divya\Data Science\AI Projects\FinancePolicyAuditor"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

(Optional) Copy `.env.example` to `.env` and add your **Azure OpenAI** or **Anthropic** credentials. Without keys, the app runs out-of-the-box in `rule_based_fallback` mode.

## Run the Streamlit Web UI

```powershell
streamlit run app.py
```

## Run Tests

```powershell
$env:PYTHONPATH="src"
pytest -v
```
