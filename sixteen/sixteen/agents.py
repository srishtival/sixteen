"""
agents.py — CrewAI agent definitions.
Agents are initialized with an LLM and used by the Crew pipeline.
"""

import os
from dotenv import load_dotenv
load_dotenv()

from crewai import Agent
from langchain_openai import ChatOpenAI
from config import LLM_MODEL, LLM_TEMPERATURE


# ═══════════════════════════════════════════
# LLM Instance
# ═══════════════════════════════════════════

llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
)


# ═══════════════════════════════════════════
# Agent 1: Data Analyst
# ═══════════════════════════════════════════

data_analyst = Agent(
    role="Retail Data Analyst",
    goal=(
        "Analyze retail data and compute revenue per category, "
        "average delivery time per region, and return rates."
    ),
    backstory="Expert in structured data analysis using Python.",
    llm=llm,
    verbose=True,
    allow_delegation=False,
)


# ═══════════════════════════════════════════
# Agent 2: Data Quality Inspector
# ═══════════════════════════════════════════

data_quality_agent = Agent(
    role="Data Quality Inspector",
    goal=(
        "Detect and count duplicates, outliers, invalid values, "
        "format errors, and nulls."
    ),
    backstory="Specialist in identifying data inconsistencies.",
    llm=llm,
    verbose=True,
    allow_delegation=False,
)


# ═══════════════════════════════════════════
# Agent 3: Insight Generator
# ═══════════════════════════════════════════

insight_agent = Agent(
    role="Business Insight Generator",
    goal="Generate exactly 3 sentences summarizing business performance.",
    backstory="Transforms metrics into concise business insights.",
    llm=llm,
    verbose=True,
    allow_delegation=False,
)


# ═══════════════════════════════════════════
# Agent 4: Output Formatter
# ═══════════════════════════════════════════

formatter_agent = Agent(
    role="Strict Output Formatter",
    goal="Format output exactly as Q1-Q5 without any extra text.",
    backstory="Extremely strict about formatting compliance.",
    llm=llm,
    verbose=True,
    allow_delegation=False,
)