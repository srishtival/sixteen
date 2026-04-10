"""
Configuration for the Agentathon pipeline.
"""

# Team name — used for output filename
TEAM_NAME = "sixteen"

# Output filename
OUTPUT_FILE = f"{TEAM_NAME}.txt"

# LLM settings
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0

# Data file paths (tried in order)
DATA_FILE_CANDIDATES = [
    "data/train_cleaned.csv",
    "data/cleaned_data.csv",
    "data/train_data.csv",
]