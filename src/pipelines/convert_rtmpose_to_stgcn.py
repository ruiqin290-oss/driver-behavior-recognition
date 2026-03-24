import os
import re
import json
import pickle
import numpy as np
from glob import glob

ROOT = "/mnt/c/Users/QinRui/project/weizmann"
JSON_DIR = os.path.join(ROOT, "output_video")
OUT_DIR = os.path.join(ROOT, "stgcn_data")
NPY_DIR = os.path.join(OUT_DIR, "npy")
LBL_DIR = os.path.join(OUT_DIR, "labels")

os.makedirs(NPY_DIR, exist_ok=True)
os.makedirs(LBL_DIR, exist_ok=True)

# 你当前已跑通的类别
LABEL_MAP = {
    "bend": 0,
    "jack": 1,
    "jump": 2,
    "pjump": 3,
    "run": 4,
    "side": 5,
    "skip": 6,
}

def parse_label_from_name(filename: str) -> str:
    """
    从 results_shahar_bend.json 这种文件名里提取动作类别
    """
    name = os.path.basename(filename)
    name = name.replace("results_", "").replace(".json", "")

    for action in LABEL_MAP:
        if name.endswith("_" + action):
            return action

    # 处理 run1 / run2 / skip1 / skip2 这类
    if re.search(r"_run\d*$", name):
        return "run"
    if re.search(r"_skip\d*$", name):
        return "skip"

    raise ValueError(f"无法从文件名解析动作类别: {filename}")

def load_one_json(json_path: str) -> np.ndarray:
    """
    输出 shape = (3, T, 17, 1)
    C=3: x, y, score
    T=帧数
    V=17
    M=1
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data["instance_info"]
    T = len(frames)
    V = 17
    M = 1
    C = 3

    arr = np.zeros((C, T, V, M), dtype=np.float32)

    for t, frame in enumerate(frames):
        instances = frame.get("instances", [])
        if len(instances) == 0:
            continue

        # 单人数据集，默认取第一个人
        person = instances[0]
        keypoints = person.get("keypoints", [])
        scores = person.get("keypoint_scores", [])

        if len(keypoints) != V or len(scores) != V:
            continue

        for v in range(V):
            x, y = keypoints[v]
            s = scores[v]
            arr[0, t, v, 0] = x
            arr[1, t, v, 0] = y
            arr[2, t, v, 0] = s

    return arr

def main():
    json_files = sorted(glob(os.path.join(JSON_DIR, "results_*.json")))
    if not json_files:
        raise FileNotFoundError(f"没找到 JSON: {JSON_DIR}")

    sample_names = []
    labels = []
    arrays = []

    for jp in json_files:
        sample_name = os.path.basename(jp).replace("results_", "").replace(".json", "")
        action = parse_label_from_name(jp)
        label = LABEL_MAP[action]

        arr = load_one_json(jp)

        sample_names.append(sample_name)
        labels.append(label)
        arrays.append(arr)

        print(f"[OK] {sample_name:20s} action={action:6s} label={label} shape={arr.shape}")

    # 统一到最大帧长，零填充
    max_T = max(x.shape[1] for x in arrays)
    N = len(arrays)
    C, V, M = 3, 17, 1

    all_data = np.zeros((N, C, max_T, V, M), dtype=np.float32)
    for i, arr in enumerate(arrays):
        T = arr.shape[1]
        all_data[i, :, :T, :, :] = arr

    npy_path = os.path.join(NPY_DIR, "weizmann_joint.npy")
    pkl_path = os.path.join(LBL_DIR, "weizmann_label.pkl")
    txt_path = os.path.join(LBL_DIR, "label_map.txt")

    np.save(npy_path, all_data)

    with open(pkl_path, "wb") as f:
        pickle.dump((sample_names, labels), f)

    with open(txt_path, "w", encoding="utf-8") as f:
        for k, v in LABEL_MAP.items():
            f.write(f"{v} {k}\n")

    print("\n=== DONE ===")
    print("data saved to :", npy_path)
    print("label saved to:", pkl_path)
    print("label map to  :", txt_path)
    print("final shape   :", all_data.shape)

if __name__ == "__main__":
    main()