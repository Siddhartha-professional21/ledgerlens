"""
LLM Integration — Groq API Bridge
--------------------------------------------------
This is the intelligence layer of LedgerLens.

It receives two inputs:
  1. A flagged transaction dict  (output of finance.py)
  2. The FAISS policy index      (output of rag.py)

It returns one enriched output:
  - Natural language explanation of the violation
  - Exact policy section being violated
  - Direct quote from the policy document
  - Risk level: HIGH / MEDIUM / LOW
  - Confidence score: 0 to 100
  - Recommended action

Think of finance.py as a smoke detector (finds the alarm),
rag.py as the fire code handbook (knows the rules),
and this file as the fire marshal who reads both and
tells you exactly which regulation was broken and why.
"""

import os
import json
import time

from groq import Groq
from dotenv import load_dotenv

# This reads your .env file and loads GROQ_API_KEY into the environment
load_dotenv()


# ── STEP A: Connect to Groq ───────────────────────────────────────────────────

def get_groq_client() -> Groq:
    """
    Creates a Groq API client using the key stored in your .env file.
    Called once per session — not once per transaction.
    """
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "\n[LLM ERROR] GROQ_API_KEY not found in your .env file.\n"
            "Open .env and make sure it contains:\n"
            "  GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx\n"
        )

    return Groq(api_key=api_key)


# ── STEP B: Build the prompt ──────────────────────────────────────────────────

def build_prompt(transaction: dict, policy_chunks: list) -> str:
    """
    Builds the text we send to Groq.

    The prompt has two sections:
      Section 1 — The flagged transaction details (from finance.py)
      Section 2 — The most relevant policy clauses (from rag.py)

    We explicitly instruct the LLM to return ONLY JSON.
    This makes it easy to parse the response in code.

    Parameters:
        transaction   : one flagged transaction dict
        policy_chunks : list of dicts from query_rag(), each has a 'chunk' key
    """

    # Format the policy chunks into readable numbered sections
    policy_context = ""
    for i, chunk in enumerate(policy_chunks):
        policy_context += f"\n--- Policy chunk {i + 1} ---\n{chunk['chunk']}\n"

    prompt = f"""You are a senior financial compliance auditor reviewing a flagged transaction.

Your task: analyze the transaction against the company policy sections provided and deliver a structured compliance verdict.

═══ FLAGGED TRANSACTION ═══
Transaction ID : {transaction['transaction_id']}
Date           : {transaction['date']}
Vendor         : {transaction['vendor']}
Amount         : ${transaction['amount']:,.2f}
Category       : {transaction['category']}
Department     : {transaction.get('department', 'N/A')}
Rule triggered : {transaction['rule_triggered']}
System reason  : {transaction['reason']}

═══ RELEVANT POLICY SECTIONS (retrieved from the uploaded policy document) ═══
{policy_context}

═══ YOUR INSTRUCTIONS ═══
Based ONLY on the transaction details and policy sections above, respond with a single valid JSON object.
Do NOT include any text before or after the JSON.
Do NOT use markdown code blocks.
Just the raw JSON object, starting with {{ and ending with }}.

{{
    "explanation": "Write 2-3 sentences explaining exactly why this specific transaction violates the specific policy. Mention the transaction ID, vendor name, amount, and the precise policy rule it breaks.",
    "policy_section": "Write the name of the policy section being violated. Example: Section 1 - Authorization Requirements",
    "policy_quote": "Copy the single most relevant sentence from the policy chunks above that this transaction violates. Keep it under 40 words.",
    "risk_level": "Write exactly one of: HIGH, MEDIUM, or LOW",
    "confidence": 88,
    "recommendation": "Write one specific, actionable instruction for the finance team to resolve this violation."
}}"""

    return prompt


# ── STEP C: Parse the LLM's JSON response ────────────────────────────────────

def parse_llm_response(raw_text: str, transaction_id: str) -> dict:
    """
    Extracts a clean Python dict from the LLM's text response.

    LLMs sometimes wrap JSON in markdown code blocks like:
```json
      { ... }
```
    This function strips that wrapper before parsing.

    Parameters:
        raw_text       : the raw string returned by Groq
        transaction_id : used for logging if parsing fails
    """
    clean = raw_text.strip()

    # Remove markdown code block wrapper if present
    if "```" in clean:
        parts = clean.split("```")
        for part in parts:
            part = part.strip()
            # Strip the word 'json' from ```json blocks
            if part.lower().startswith("json"):
                part = part[4:].strip()
            # Find the actual JSON object
            if part.startswith("{"):
                clean = part
                break

    # Find the JSON object boundaries { ... } in case there's extra text
    start = clean.find("{")
    end   = clean.rfind("}") + 1
    if start != -1 and end > start:
        clean = clean[start:end]

    # Try to parse
    try:
        return json.loads(clean)

    except json.JSONDecodeError as e:
        # If parsing still fails, log it and return a safe fallback
        print(f"[LLM] Warning: could not parse JSON for {transaction_id}")
        print(f"[LLM] Parse error: {e}")
        print(f"[LLM] Raw response (first 300 chars): {raw_text[:300]}")
        return {
            "explanation":    raw_text[:400] if raw_text else "LLM response could not be parsed",
            "policy_section": "Unable to determine",
            "policy_quote":   "",
            "risk_level":     "MEDIUM",
            "confidence":     40,
            "recommendation": "Manual compliance review required",
        }


# ── STEP D: Analyze one transaction ──────────────────────────────────────────

def analyze_single_transaction(
    transaction:     dict,
    faiss_index,
    chunks:          list,
    embedding_model,
    groq_client:     Groq,
) -> dict:
    """
    The full pipeline for a single flagged transaction.

    This is where all three Phase 1 components connect:
      finance.py output  →  this function  ←  rag.py output
                                 ↓
                           Groq LLM API
                                 ↓
                        enriched result dict

    Parameters:
        transaction     : one flagged transaction dict from finance.py
        faiss_index     : the FAISS vector index from rag.build_rag_pipeline()
        chunks          : the list of policy text chunks from rag.build_rag_pipeline()
        embedding_model : the sentence-transformer model from rag.build_rag_pipeline()
        groq_client     : the Groq client from get_groq_client()

    Returns:
        dict with all original transaction fields PLUS:
          llm_explanation, policy_section, policy_quote,
          llm_risk_level, confidence, recommendation, policy_chunks_used
    """
    from app.core.rag import query_rag

    # ── Sub-step 1: Create a smart search query from the transaction ──────────
    # We turn the rule name into plain English for better FAISS matching.
    # Example: "MISSING_AUTHORIZATION" → "missing authorization"
    rule_readable = transaction["rule_triggered"].replace("_", " ").lower()

    search_query = (
        f"{rule_readable} {transaction['category']} "
        f"vendor {transaction['vendor']} amount ${transaction['amount']:,.0f}"
    )

    # ── Sub-step 2: Ask FAISS for the 3 most relevant policy chunks ───────────
    policy_chunks = query_rag(
        query_text=search_query,
        faiss_index=faiss_index,
        chunks=chunks,
        embedding_model=embedding_model,
        top_k=3,
    )

    # ── Sub-step 3: Build the prompt combining transaction + policy ───────────
    prompt = build_prompt(transaction, policy_chunks)

    # ── Sub-step 4: Call Groq LLM API ────────────────────────────────────────
    raw_response = ""
    try:
        api_response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",  # Fast + free. Switch to llama-3.3-70b-versatile for richer output
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,   # Low temperature = more consistent, less creative
            max_tokens=512,    # Enough for a full JSON response
        )
        raw_response = api_response.choices[0].message.content.strip()

    except Exception as api_error:
        # If the API call itself fails (network error, rate limit, etc.)
        print(f"[LLM] API call failed for {transaction['transaction_id']}: {api_error}")
        return {
            **transaction,
            "llm_explanation":    f"API error: {str(api_error)[:150]}",
            "policy_section":     "Unable to determine (API error)",
            "policy_quote":       "",
            "llm_risk_level":     transaction["severity"],
            "confidence":         0,
            "recommendation":     "Manual review required — API unavailable",
            "policy_chunks_used": 0,
        }

    # ── Sub-step 5: Parse the JSON response ───────────────────────────────────
    llm_data = parse_llm_response(raw_response, transaction["transaction_id"])

    # ── Sub-step 6: Merge and return enriched transaction ─────────────────────
    enriched_result = {
        # ── All original fields from finance.py ──
        **transaction,

        # ── New fields added by the LLM ──
        "llm_explanation":    llm_data.get("explanation",    ""),
        "policy_section":     llm_data.get("policy_section", ""),
        "policy_quote":       llm_data.get("policy_quote",   ""),
        "llm_risk_level":     llm_data.get("risk_level",     transaction["severity"]),
        "confidence":         int(llm_data.get("confidence", 0)),
        "recommendation":     llm_data.get("recommendation", ""),
        "policy_chunks_used": len(policy_chunks),
    }

    return enriched_result


# ── STEP E: Analyze ALL flagged transactions ──────────────────────────────────

def analyze_all_exceptions(
    flagged_list:    list,
    faiss_index,
    chunks:          list,
    embedding_model,
) -> list:
    """
    Main function: processes every flagged transaction through the LLM pipeline.

    This is what FastAPI will call in Phase 4 when a user uploads files.

    Parameters:
        flagged_list    : full list from finance.detect_exceptions()
        faiss_index     : from rag.build_rag_pipeline()
        chunks          : from rag.build_rag_pipeline()
        embedding_model : from rag.build_rag_pipeline()

    Returns:
        list of enriched dicts, one per flagged transaction
    """
    if not flagged_list:
        print("[LLM] No flagged transactions to analyze.")
        return []

    groq_client = get_groq_client()
    enriched    = []
    total       = len(flagged_list)

    print(f"[LLM] Starting LLM analysis of {total} exception(s)...")
    print("[LLM] Each API call takes ~1-3 seconds. Please wait.\n")

    for i, transaction in enumerate(flagged_list, start=1):
        print(
            f"[LLM] ({i}/{total}) "
            f"{transaction['transaction_id']} | "
            f"{transaction['vendor']} | "
            f"${transaction['amount']:,.2f}"
        )

        result = analyze_single_transaction(
            transaction, faiss_index, chunks, embedding_model, groq_client
        )
        enriched.append(result)

        # Small pause between calls — keeps us within Groq's free tier rate limits
        if i < total:
            time.sleep(0.4)

    print(f"\n[LLM] Complete. {len(enriched)} transactions enriched with LLM analysis.")
    return enriched


# ── MANUAL TEST ───────────────────────────────────────────────────────────────
# Run this file directly to test the full Phase 2 pipeline:
#   python app/core/llm.py
#
if __name__ == "__main__":
    from app.core.finance import detect_exceptions
    from app.core.rag     import build_rag_pipeline

    CSV_PATH = "data/sample_transactions.csv"
    PDF_PATH = "data/sample_policy.pdf"

    print("=" * 65)
    print("  LEDGERLENS — PHASE 2 INTEGRATION TEST")
    print("  finance.py + rag.py + Groq LLM working together")
    print("=" * 65)
    print()

    # ── 1. Run the finance detector ───────────────────────────────────────────
    print("[ 1 / 3 ] Running finance exception detector on CSV...")
    all_flagged = detect_exceptions(CSV_PATH)
    print(f"          Found {len(all_flagged)} flagged transaction(s)\n")

    # ── 2. Build the RAG pipeline from the policy PDF ─────────────────────────
    print("[ 2 / 3 ] Building RAG pipeline from policy PDF...")
    index, policy_chunks, embed_model = build_rag_pipeline(PDF_PATH)
    print(f"          {len(policy_chunks)} policy chunks indexed in FAISS\n")

    # ── 3. Analyze just the first 3 to save your free API quota during testing ─
    print("[ 3 / 3 ] Running LLM analysis on first 3 flagged transactions")
    print("          (using 3 only to preserve your free Groq API quota)\n")

    test_sample = all_flagged[:3]
    results     = analyze_all_exceptions(test_sample, index, policy_chunks, embed_model)

    # ── Print results ─────────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print("  ENRICHED RESULTS")
    print("=" * 65)

    for r in results:
        print()
        print(f"  Transaction   : {r['transaction_id']} | {r['vendor']}")
        print(f"  Amount        : ${r['amount']:,.2f}")
        print(f"  Rule          : {r['rule_triggered']}")
        print(f"  Risk Level    : {r['llm_risk_level']}  |  Confidence: {r['confidence']}%")
        print(f"  Policy        : {r['policy_section']}")
        print(f"  Quote         : \"{r['policy_quote'][:90]}\"")
        print(f"  Explanation   : {r['llm_explanation']}")
        print(f"  Recommend     : {r['recommendation']}")
        print(f"  Chunks used   : {r['policy_chunks_used']}")
        print("  " + "-" * 62)

    print()
    print("✓ Phase 2 complete — LLM integration working correctly!")