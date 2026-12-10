"""Central configuration. Every value can be overridden with an environment variable (see .env.example)."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _flag(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# ---- optional local LLM (used only as an intent fallback when the rules don't match) ----
# Prefer the model folder created by download_model.py; otherwise fall back to the Hugging Face id.
LOCAL_MODEL_DIR = os.path.join(BASE_DIR, "models", "Qwen2.5-0.5B-Instruct")
MODEL_NAME = os.getenv("LAB_MODEL_NAME") or (
    LOCAL_MODEL_DIR if os.path.isdir(LOCAL_MODEL_DIR) else "Qwen/Qwen2.5-0.5B-Instruct")
USE_LOCAL_LLM = _flag("LAB_USE_LLM", True)
# 1 = never download; set LAB_LOCAL_FILES_ONLY=0 once to download the model on first run.
LOCAL_FILES_ONLY = _flag("LAB_LOCAL_FILES_ONLY", True)
LLM_CONFIDENCE_THRESHOLD = 0.5

# ---- mock back-end data ----
BOOKINGS_FILE = os.getenv("LAB_BOOKINGS_FILE", os.path.join(BASE_DIR, "bookings.json"))
TESTS_FILE = os.getenv("LAB_TESTS_FILE", os.path.join(BASE_DIR, "tests.json"))

# Canonical names must match "test_name" in tests.json.
TEST_ALIASES = {
    "Lipid Profile": ["lipid profile", "lipid", "cholesterol"],
    "Complete Blood Count": ["complete blood count", "blood count", "cbc"],
    "Thyroid Profile": ["thyroid profile", "thyroid", "tsh"],
    "Chest X-Ray": ["chest x-ray", "chest xray", "chest x ray", "chest"],
    "Knee X-Ray": ["knee x-ray", "knee xray", "knee x ray", "knee"],
}

SUPPORTED_LOCATIONS = {
    "Andheri West": ["andheri west", "andheri"],
    "Borivali West": ["borivali west", "borivali"],
}

# Home-collection slots: hourly, one phlebotomist (capacity 1) per area per slot.
SLOT_TIMES = ["%02d:00" % h for h in range(7, 19)]  # 07:00 .. 18:00
SLOT_CAPACITY = 1
MAX_DAYS_AHEAD = 60
