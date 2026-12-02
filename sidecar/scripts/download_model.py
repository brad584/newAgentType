"""Download allenai/olmicro-275m-base (smallest Olmicro) for the sidecar experiments."""
import os
from huggingface_hub import snapshot_download

REPO = "allenai/olmicro-275m-base"
LOCAL = os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base")

path = snapshot_download(
    repo_id=REPO,
    local_dir=os.path.abspath(LOCAL),
    max_workers=4,
)
print("downloaded to:", path)
for f in sorted(os.listdir(path)):
    print(" ", f)
