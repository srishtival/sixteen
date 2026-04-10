"""
main.py — Agentathon Pipeline Orchestrator

Flow:
  1. Load & preprocess data  (Python)
  2. Compute Q1–Q4           (Python — no LLM needed)
  3. Generate Q5             (CrewAI agent → LLM, with template fallback)
  4. Format & save output    (Python)

Output file: sixteen.txt
"""

import os
import sys
from dotenv import load_dotenv
load_dotenv()

from utils import (
    load_data,
    preprocess,
    compute_q1,
    compute_q2,
    compute_q3,
    compute_q4,
    generate_q5_fallback,
    format_output,
)
from config import OUTPUT_FILE


# ═══════════════════════════════════════════
# Q5 via CrewAI (LLM-powered summary)
# ═══════════════════════════════════════════

def generate_q5_with_crew(q1, q2, q4):
    """
    Use a CrewAI Crew (1 agent, 1 task) to generate Q5.
    Falls back to template if anything fails.
    """
    try:
        from crewai import Crew
        from tasks import create_q5_task
        from agents import insight_agent

        task = create_q5_task(q1, q2, q4)

        crew = Crew(
            agents=[insight_agent],
            tasks=[task],
            verbose=True,
        )

        result = crew.kickoff()
        q5 = str(result).strip()

        # Sanity check: must be reasonable length
        if len(q5) < 30 or len(q5) > 2000:
            raise ValueError(f"Q5 length suspect ({len(q5)} chars)")

        # Strip any markdown/bullet artifacts the LLM might add
        q5 = q5.replace("**", "").replace("- ", "").strip()

        print("✅ Q5 generated via CrewAI")
        return q5

    except Exception as e:
        print(f"⚠️  CrewAI Q5 failed ({e}), using template fallback")
        return generate_q5_fallback(q1, q2, q4)


# ═══════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════

def run_pipeline(file_path):
    """
    End-to-end pipeline:
      Load → Preprocess → Compute Q1-Q4 → Generate Q5 → Format → Return
    """
    print("=" * 60)
    print("  AGENTATHON PIPELINE — Team Sixteen")
    print("=" * 60)

    # ── Step 1: Load raw data ──
    print("\n📂 Step 1: Loading data...")
    df_raw = load_data(file_path)
    print(f"   → {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")

    # ── Step 2: Preprocess ──
    print("\n🔧 Step 2: Preprocessing...")
    df = preprocess(df_raw.copy())
    print("   → Column types normalised, numerics converted")

    # ── Step 3: Compute Q1–Q4 ──
    print("\n📊 Step 3: Computing Q1 (Revenue per Category)...")
    q1 = compute_q1(df)
    print(f"   → {len(q1)} categories")

    print("\n📊 Step 4: Computing Q2 (Avg Delivery Days per Region)...")
    q2 = compute_q2(df)
    print(f"   → {len(q2)} regions")

    print("\n📊 Step 5: Computing Q3 (Data Quality Metrics)...")
    q3 = compute_q3(df_raw)
    for k, v in q3.items():
        print(f"   → {k}: {v}")

    print("\n📊 Step 6: Computing Q4 (Return Rate per Payment Method)...")
    q4 = compute_q4(df)
    print(f"   → {len(q4)} payment methods")

    # ── Step 4: Generate Q5 via CrewAI ──
    print("\n🤖 Step 7: Generating Q5 (Business Summary via CrewAI)...")
    q5 = generate_q5_with_crew(q1, q2, q4)

    # ── Step 5: Format output ──
    print("\n📝 Step 8: Formatting final output...")
    output = format_output(q1, q2, q3, q4, q5)

    return output


# ═══════════════════════════════════════════
# SAVE OUTPUT
# ═══════════════════════════════════════════

def save_output(text, filename=None):
    """Write output to the team file."""
    if filename is None:
        filename = OUTPUT_FILE
    with open(filename, "w") as f:
        f.write(text)
    print(f"\n✅ Output saved to {filename}")


# ═══════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════

if __name__ == "__main__":

    # 🔥 Change this path for test data
    file_path = "data/train_data.csv"

    output = run_pipeline(file_path)
    save_output(output)

    print("\n" + "=" * 60)
    print("  FINAL OUTPUT")
    print("=" * 60)
    print(output)