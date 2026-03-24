from pathlib import Path
import pickle
import numpy as np
import cv2

root = Path(__file__).resolve().parents[1]

input_pkl = root / "skeleton_data" / "result.pkl"
input_video = root / "output_video" / "result.mp4"
output_pkl = root / "mmaction2_data" / "result_mmaction2.pkl"

max_person = 2
num_keypoints = 17
label = 0

# 读取原始关键点
with open(input_pkl, "rb") as f:
    raw_data = pickle.load(f)

# 读取视频宽高
cap = cv2.VideoCapture(str(input_video))
if not cap.isOpened():
    raise FileNotFoundError(f"无法打开视频: {input_video}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

total_frames = len(raw_data)
print("总帧数:", total_frames)
print("视频宽高:", width, height)

# keypoint: (M, T, V, C)
keypoint = np.zeros((max_person, total_frames, num_keypoints, 2), dtype=np.float32)
keypoint_score = np.ones((max_person, total_frames, num_keypoints), dtype=np.float32)

def person_size(kp: np.ndarray) -> float:
    x = kp[:, 0]
    y = kp[:, 1]
    return float((x.max() - x.min()) * (y.max() - y.min()))

for t, frame_persons in enumerate(raw_data):
    if len(frame_persons) == 0:
        continue

    persons = [np.asarray(p, dtype=np.float32) for p in frame_persons]
    persons = sorted(persons, key=person_size, reverse=True)[:max_person]

    for m, kp in enumerate(persons):
        if kp.shape != (num_keypoints, 2):
            raise ValueError(f"第 {t} 帧第 {m} 个人的关键点 shape 异常: {kp.shape}")
        keypoint[m, t] = kp

mmaction_data = {
    "split": {
        "train": ["sample_001"],
        "val": ["sample_001"]
    },
    "annotations": [
        {
            "frame_dir": "sample_001",
            "total_frames": total_frames,
            "label": label,
            "img_shape": (height, width),
            "original_shape": (height, width),
            "start_index": 0,
            "modality": "Pose",
            "keypoint": keypoint,
            "keypoint_score": keypoint_score
        }
    ]
}

output_pkl.parent.mkdir(parents=True, exist_ok=True)

with open(output_pkl, "wb") as f:
    pickle.dump(mmaction_data, f)

print("转换完成:", output_pkl)
print("keypoint shape:", keypoint.shape)
print("keypoint_score shape:", keypoint_score.shape)