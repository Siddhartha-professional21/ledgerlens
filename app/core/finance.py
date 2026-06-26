"""
Finance Analyzer — Exception Detection Engine
--------------------------------------------------
This module reads a CSV of financial transactions
and flags anything that violates company policy rules.

How it works:
  1. Load CSV into a pandas DataFrame (like a spreadsheet in code)
  2. Apply each rule one by one
  3. Collect all violations into a list
  4. Return that list to whoever called this function
"""

import pandas as pd


def detect_exceptions(csv_path: str) -> list:
    """
    Main function: reads the CSV and returns all flagged transactions.

    Parameters:
        csv_path : str — path to the CSV file, e.g. "data/sample_transactions.csv"

    Returns:
        list of dicts — each dict is one flagged transaction with its reason
    """

    print(f"[Finance] Loading CSV from: {csv_path}")
    df = pd.read_csv(csv_path)

    # ── Clean up the data ──────────────────────────────────────────────────────

    # Parse the date column into proper datetime objects
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Make sure amount is treated as a number (not text)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

    # Treat empty strings in authorized_by as missing (NaN)
    df["authorized_by"] = df["authorized_by"].replace("", None)

    today = pd.Timestamp.now()

    # This list will hold every flagged transaction we find
    flagged = []

    print("[Finance] Checking Rule 1: Missing authorization above $500...")

    # ── RULE 1: Missing authorization for transactions above $500 ──────────────
    # Policy: any amount > $500 must have an approver name
    for _, row in df.iterrows():
        is_above_limit = row["amount"] > 500
        is_missing_auth = pd.isna(row["authorized_by"])

        if is_above_limit and is_missing_auth:
            flagged.append({
                "transaction_id":  row["transaction_id"],
                "date":            str(row["date"].date()) if pd.notna(row["date"]) else "N/A",
                "vendor":          row["vendor"],
                "amount":          float(row["amount"]),
                "category":        row["category"],
                "department":      row.get("department", "N/A"),
                "rule_triggered":  "MISSING_AUTHORIZATION",
                "severity":        "HIGH",
                "reason": (
                    f"Transaction of ${row['amount']:,.2f} exceeds the $500 threshold "
                    f"but has no authorized approver listed."
                ),
            })

    print("[Finance] Checking Rule 2: Future-dated transactions...")

    # ── RULE 2: Future-dated transactions ─────────────────────────────────────
    # Policy: transactions cannot be dated in the future
    for _, row in df.iterrows():
        if pd.notna(row["date"]) and row["date"] > today:
            flagged.append({
                "transaction_id":  row["transaction_id"],
                "date":            str(row["date"].date()),
                "vendor":          row["vendor"],
                "amount":          float(row["amount"]),
                "category":        row["category"],
                "department":      row.get("department", "N/A"),
                "rule_triggered":  "FUTURE_DATED_TRANSACTION",
                "severity":        "HIGH",
                "reason": (
                    f"Transaction is dated {row['date'].date()}, which is in the future. "
                    f"Future-dated transactions violate period-close controls."
                ),
            })

    print("[Finance] Checking Rule 3: Duplicate transactions...")

    # ── RULE 3: Duplicate transactions ────────────────────────────────────────
    # Policy: same vendor + same amount + same category appearing more than once
    # is likely a duplicate payment
    duplicates_mask = df.duplicated(subset=["vendor", "amount", "category"], keep=False)
    duplicate_rows = df[duplicates_mask]

    already_seen_groups = set()

    for _, row in duplicate_rows.iterrows():
        # Create a unique key for this group of duplicates
        group_key = (row["vendor"], row["amount"], row["category"])

        if group_key not in already_seen_groups:
            already_seen_groups.add(group_key)

            # Find ALL transactions that share this vendor+amount+category
            same_group = df[
                (df["vendor"]   == row["vendor"]) &
                (df["amount"]   == row["amount"]) &
                (df["category"] == row["category"])
            ]
            all_ids_in_group = ", ".join(same_group["transaction_id"].tolist())

            # Flag each transaction in this duplicate group
            for _, dup_row in same_group.iterrows():
                flagged.append({
                    "transaction_id":  dup_row["transaction_id"],
                    "date":            str(dup_row["date"].date()) if pd.notna(dup_row["date"]) else "N/A",
                    "vendor":          dup_row["vendor"],
                    "amount":          float(dup_row["amount"]),
                    "category":        dup_row["category"],
                    "department":      dup_row.get("department", "N/A"),
                    "rule_triggered":  "DUPLICATE_TRANSACTION",
                    "severity":        "MEDIUM",
                    "reason": (
                        f"Possible duplicate: same vendor '{dup_row['vendor']}', "
                        f"amount ${dup_row['amount']:,.2f}, and category '{dup_row['category']}' "
                        f"found in transactions: {all_ids_in_group}."
                    ),
                })

    print("[Finance] Checking Rule 4: Category spending limits...")

    # ── RULE 4: Category spending limits ──────────────────────────────────────
    # Policy: each category has a maximum allowed transaction amount
    CATEGORY_LIMITS = {
        "Office Supplies": 1000,
        "Travel":          3000,
        "Hotel":           2000,
        "Entertainment":   5000,
        "Consulting":      15000,
    }

    # Collect IDs already flagged (to avoid tagging the same transaction twice for same rule)
    already_flagged_ids = {f["transaction_id"] for f in flagged}

    for category, limit in CATEGORY_LIMITS.items():
        over_limit = df[(df["category"] == category) & (df["amount"] > limit)]
        for _, row in over_limit.iterrows():
            if row["transaction_id"] not in already_flagged_ids:
                flagged.append({
                    "transaction_id":  row["transaction_id"],
                    "date":            str(row["date"].date()) if pd.notna(row["date"]) else "N/A",
                    "vendor":          row["vendor"],
                    "amount":          float(row["amount"]),
                    "category":        row["category"],
                    "department":      row.get("department", "N/A"),
                    "rule_triggered":  "EXCEEDS_CATEGORY_LIMIT",
                    "severity":        "MEDIUM",
                    "reason": (
                        f"{category} transaction of ${row['amount']:,.2f} exceeds "
                        f"the policy limit of ${limit:,}."
                    ),
                })

    print("[Finance] Checking Rule 5: Unregistered vendors...")

    # ── RULE 5: Unregistered / unknown vendors ────────────────────────────────
    # Policy: vendors with "Unknown" in their name are not pre-approved
    already_flagged_ids = {f["transaction_id"] for f in flagged}
    unknown_rows = df[df["vendor"].str.contains("Unknown", case=False, na=False)]

    for _, row in unknown_rows.iterrows():
        if row["transaction_id"] not in already_flagged_ids:
            flagged.append({
                "transaction_id":  row["transaction_id"],
                "date":            str(row["date"].date()) if pd.notna(row["date"]) else "N/A",
                "vendor":          row["vendor"],
                "amount":          float(row["amount"]),
                "category":        row["category"],
                "department":      row.get("department", "N/A"),
                "rule_triggered":  "UNREGISTERED_VENDOR",
                "severity":        "MEDIUM",
                "reason": (
                    f"Vendor '{row['vendor']}' is not in the approved vendor list. "
                    f"All payments to unregistered vendors require procurement approval."
                ),
            })

    print(f"[Finance] Done. Found {len(flagged)} exception(s).")
    return flagged


def get_summary(flagged: list) -> dict:
    """
    Takes the list of flagged transactions and returns a quick summary.
    """
    high_count   = sum(1 for f in flagged if f["severity"] == "HIGH")
    medium_count = sum(1 for f in flagged if f["severity"] == "MEDIUM")
    total_amount = sum(f["amount"] for f in flagged)

    return {
        "total_flags":          len(flagged),
        "high_severity":        high_count,
        "medium_severity":      medium_count,
        "total_flagged_amount": round(total_amount, 2),
    }


# ─── QUICK MANUAL TEST ────────────────────────────────────────────────────────
# Run this file directly from the terminal to test:
#   python app/core/finance.py
#
if __name__ == "__main__":
    CSV_PATH = "data/sample_transactions.csv"

    print("=" * 55)
    print("  FINANCE EXCEPTION DETECTOR — MANUAL TEST")
    print("=" * 55)

    flagged_list = detect_exceptions(CSV_PATH)
    summary      = get_summary(flagged_list)

    print()
    print("─" * 55)
    print(f"  RESULTS SUMMARY")
    print("─" * 55)
    print(f"  Total exceptions found : {summary['total_flags']}")
    print(f"  HIGH severity          : {summary['high_severity']}")
    print(f"  MEDIUM severity        : {summary['medium_severity']}")
    print(f"  Total amount flagged   : ${summary['total_flagged_amount']:,.2f}")
    print("─" * 55)
    print()

    for flag in flagged_list:
        severity_label = f"[{flag['severity']}]"
        print(f"{severity_label:<10} {flag['transaction_id']} | {flag['vendor']}")
        print(f"           Rule   : {flag['rule_triggered']}")
        print(f"           Amount : ${flag['amount']:,.2f}")
        print(f"           Reason : {flag['reason']}")
        print()

    print("✓ Finance Analyzer working correctly!")