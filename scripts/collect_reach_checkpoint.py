"""Copy the Phase 2 checkpoint from the training system without loading pickle files."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

STEPS = 1_806_336
MODEL = f"ppo_reach_{STEPS}.zip"
NAMES = (
    MODEL,
    f"vecnorm_{STEPS}.pkl",
    "selected_checkpoint.json",
    "training_logs.npz",
    "surrogate_binary_f30.pt",
    "oracle_evals.npz",
    "surrogate_safety_f30.pt",
)
DEFAULT_SOURCE = Path("/mnt/kuorong/workplace/bigym2-assets/reach_rl")
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "data/bigym2/reach_rl"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(src, dest):
    model = src / MODEL
    if not model.is_file():
        raise FileNotFoundError(f"未找到 {model}。请用 --source 指定 reach_rl 所在目录。")
    with zipfile.ZipFile(model) as z:
        if "policy.pth" not in z.namelist() or z.testzip() is not None:
            raise ValueError("PPO 压缩包缺少策略文件或校验失败")
        if json.loads(z.read("data")).get("num_timesteps") != STEPS:
            raise ValueError("PPO 步数与 Phase 2 不符")
    meta = src / "selected_checkpoint.json"
    if meta.is_file() and json.loads(meta.read_text(encoding="utf-8"))["chosen"]["steps"] != STEPS:
        raise ValueError("selected_checkpoint.json 指向其他检查点")
    paths = [src / name for name in NAMES if (src / name).is_file()]
    digests = {p.name: sha256(p) for p in paths}
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in digests.items():
        target = dest / name
        if target.exists() and sha256(target) != expected:
            raise FileExistsError(f"同名文件内容不同，已停止，不覆盖 {target}")
    for p in paths:
        target = dest / p.name
        if not target.exists():
            with p.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
        if sha256(target) != digests[p.name]:
            raise OSError(f"复制后校验失败 {target}")
        print(digests[p.name], target)
    for name in NAMES:
        if name not in digests:
            print("来源目录缺少", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    collect(args.source, args.dest)


if __name__ == "__main__":
    main()
