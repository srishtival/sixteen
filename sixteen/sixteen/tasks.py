"""
tasks.py — CrewAI task creation functions.
Tasks use pre-computed results for reliability;
LLM is only used for Q5 (natural language generation).
"""

from crewai import Task
from agents import insight_agent


def create_q5_task(q1, q2, q4):
    """
    Create a CrewAI Task that asks the insight_agent to generate
    exactly 3 sentences summarizing the key business findings.

    The actual metrics are pre-computed in Python and passed in
    via the task description so the LLM only does text generation.
    """
    from utils import extract_key_insights
    info = extract_key_insights(q1, q2, q4)

    description = (
        "Write EXACTLY 3 sentences (no more, no less) summarizing these retail insights.\n"
        "\n"
        f"- Top revenue category: {info['top_category']} with total revenue {info['top_revenue']}\n"
        f"- Slowest delivery region: {info['slow_region']} with {info['slow_days']} average days\n"
        f"- Highest return rate: {info['high_return_method']} at {info['high_return_rate']}%\n"
        "\n"
        "Rules:\n"
        "- Sentence 1 must be about the top revenue category.\n"
        "- Sentence 2 must be about the slowest delivery region.\n"
        "- Sentence 3 must be about the highest return-rate payment method.\n"
        "- Output ONLY the 3 sentences as plain text. No bullets, no markdown, no labels.\n"
    )

    return Task(
        description=description,
        expected_output="Exactly 3 plain-text sentences.",
        agent=insight_agent,
    )