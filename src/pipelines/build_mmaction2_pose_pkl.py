import os
import re
import json
import pickle
import numpy as np
from glob import glob

ROOT = "/mnt/c/Users/QinRui/project/weizmann"
JSON_DIR = os.path.join(ROOT, "output_video")
OUT_PKL = "/mnt/c/Users/QinRui/project/mmaction2/data/weizmann/weizmann_label.pkl"

LABEL_MAP = {
    "bend": 0,
    "jack": 1,
    "jump": 2,
    "pjump": 3,
    "run": 4,
    "side": 5,
    "skip": 6,
}

def parse_label(name: str) -> tuple[str, int]:
    stem = os.path.basename(name).replace("results_", "").replace(".json", "")
    for action, label in LABEL_MAP.items():
        if stem.endswith("_" + action):
            return action, label
    if re.search(r"_run\d*$", stem):
        return "run", LABEL_MAP["run"]
    if re.search(r"_skip\d*$", stem):
        return "skip", LABEL_MAP["skip"]
    raise ValueError(f"无法解析类别: {name}")

def convert_one(json_path: str):
    sample_name = os.path.basename(json_path).replace("results_", "").replace(".json", "")
    action, label = parse_label(json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data["instance_info"]
    total_frames = len(frames)
    V = 17
    M = 1

    keypoint = np.zeros((M, total_frames, V, 2), dtype=np.float32)
    keypoint_score = np.zeros((M, total_frames, V), dtype=np.float32)

    for t, frame in enumerate(frames):
        instances = frame.get("instances", [])
        if len(instances) == 0:
            continue

        person = instances[0]
        kps = person.get("keypoints", [])
        scores = person.get("keypoint_scores", [])

        if len(kps) != V or len(scores) != V:
            continue

        for v in range(V):
            keypoint[0, t, v, 0] = float(kps[v][0])  # x
            keypoint[0, t, v, 1] = float(kps[v][1])  # y
            keypoint_score[0, t, v] = float(scores[v])

    return {
        "frame_dir": sample_name,
        "label": label,
        "img_shape": (256, 256),
        "original_shape": (256, 256),  # 占位即可
        "total_frames": total_frames,
        "keypoint": keypoint,
        "keypoint_score": keypoint_score
    }

def main():
    json_files = sorted(glob(os.path.join(JSON_DIR, "results_*.json")))
    assert len(json_files) > 0, f"没找到 json: {JSON_DIR}"

    annotations = []
    for jp in json_files:
        item = convert_one(jp)
        annotations.append(item)
        print(f"[OK] {item['frame_dir']:20s} label={item['label']} frames={item['total_frames']}")

    # 简单划分：前80%训练，后20%验证
    names = [x["frame_dir"] for x in annotations]
    split_idx = int(len(names) * 0.8)
    split = {
        "train": names[:split_idx],
        "val": names[split_idx:]
    }

    out = {
        "split": split,
        "annotations": annotations
    }

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    with open(OUT_PKL, "wb") as f:
        pickle.dump(out, f)

    print("\nDONE")
    print("saved to:", OUT_PKL)
    print("num samples:", len(annotations))
    print("train:", len(split["train"]))
    print("val:", len(split["val"]))

if __name__ == "__main__":
    main()