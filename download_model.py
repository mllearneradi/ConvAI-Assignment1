from huggingface_hub import snapshot_download
from pathlib import Path

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = str(
    BASE_DIR / "models" / "Qwen2.5-0.5B-Instruct"
)

snapshot_download(
    repo_id=MODEL_NAME,
    local_dir=MODEL_PATH
)

