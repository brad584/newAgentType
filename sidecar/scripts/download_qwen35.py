"""Download RikiyaT/Qwen3.5-0.8B-weight-space-programming for the sidecar port.

Run on asus only. Reads HF token from ~/sidecar/.env (HF_TOKEN=...).
"""
import os
from huggingface_hub import snapshot_download

REPO = "RikiyaT/Qwen3.5-0.8B-weight-space-programming"
LOCAL = os.path.join(os.path.dirname(__file__), "..", "models",
                     "Qwen3.5-0.8B-weight-space-programming")

# .env on asus is formatted "HF:<token>" (colon, not KEY=VALUE). Parse it here.
env_path = os.path.expanduser("~/sidecar/.env")
if os.path.exists(env_path):
    with open(env_path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("HF:"):
                os.environ["HF_TOKEN"] = line.split(":", 1)[1].strip()
            elif line.startswith("HF_TOKEN="):
                os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip()
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))

path = snapshot_download(
    repo_id=REPO,
    local_dir=os.path.abspath(LOCAL),
    max_workers=4,
)
print("downloaded to:", path)
for f in sorted(os.listdir(path)):
    p = os.path.join(path, f)
    size = os.path.getsize(p) if os.path.isfile(p) else "-"
    print(f"  {f}  {size}")
