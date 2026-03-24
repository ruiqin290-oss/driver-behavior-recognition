import torch

# 兼容 PyTorch 2.6+ checkpoint 加载
_original_torch_load = torch.load
def patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = patched_torch_load
import numpy as np
import cv2
import os
import glob
import pickle
from tqdm import tqdm

from mmengine.registry import init_default_scope
from mmdet.utils import register_all_modules as register_mmdet_modules
from mmpose.utils import register_all_modules as register_mmpose_modules
from mmdet.apis import init_detector, inference_detector
from mmpose.apis import init_model, inference_topdown

# ================== 路径配置 ==================
video_path = "/mnt/c/Users/QinRui/project/videos/test.mp4"
output_video_path = "/mnt/c/Users/QinRui/project/output_video/result.mp4"
output_pkl_path = "/mnt/c/Users/QinRui/project/skeleton_data/result.pkl"

# ================== 模型配置 ==================
det_config = "/mnt/c/Users/QinRui/mmpose/projects/rtmpose/rtmdet/person/rtmdet_nano_320-8xb32_coco-person.py"
det_checkpoint = "https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth"

pose_config = "/mnt/c/Users/QinRui/mmpose/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py"
pose_checkpoint = glob.glob("/mnt/c/Users/QinRui/mmpose/rtmpose-m_*.pth")[0]

device = "cuda"

# ================== 注册模块 ==================
register_mmdet_modules(init_default_scope=False)
register_mmpose_modules(init_default_scope=False)

# ================== 初始化模型 ==================
init_default_scope("mmdet")
det_model = init_detector(det_config, det_checkpoint, device=device)

init_default_scope("mmpose")
pose_model = init_model(pose_config, pose_checkpoint, device=device)

# ================== 视频读取 ==================
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f"无法打开视频: {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
os.makedirs(os.path.dirname(output_pkl_path), exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

all_keypoints = []

print("开始处理视频...")

for _ in tqdm(range(frame_count)):
    ret, frame = cap.read()
    if not ret:
        break

    # 当前帧关键点列表
    frame_keypoints = []

    # ---------- 人体检测 ----------
    init_default_scope("mmdet")
    det_result = inference_detector(det_model, frame)

    pred_instances = det_result.pred_instances
    bboxes = pred_instances.bboxes.detach().cpu().numpy()
    scores = pred_instances.scores.detach().cpu().numpy()

    valid_bboxes = []
    for bbox, score in zip(bboxes, scores):
        if score > 0.5:
            valid_bboxes.append(bbox)

    # ---------- 姿态估计 ----------
    init_default_scope("mmpose")
    if len(valid_bboxes) > 0:
        valid_bboxes = np.array(valid_bboxes, dtype=np.float32)
        pose_results = inference_topdown(pose_model, frame, valid_bboxes)
    else:
        pose_results = []

    for result in pose_results:
        for result in pose_results:
            keypoints = result.pred_instances.keypoints[0]

            if hasattr(keypoints, "detach"):
                keypoints = keypoints.detach().cpu().numpy()

            frame_keypoints.append(keypoints)

            skeleton = [
                (0, 1), (0, 2), (1, 3), (2, 4),
                (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
                (5, 11), (6, 12), (11, 12),
                (11, 13), (13, 15), (12, 14), (14, 16)
            ]

            # 画点
            for x, y in keypoints:
                cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)

            # 画骨架线
            for i, j in skeleton:
                x1, y1 = keypoints[i]
                x2, y2 = keypoints[j]

                cv2.line(
                    frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 255),
                    2
                )
        frame_keypoints.append(keypoints)

        # 画关键点
        for x, y in keypoints:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)

    all_keypoints.append(frame_keypoints)
    out.write(frame)

cap.release()
out.release()

with open(output_pkl_path, "wb") as f:
    pickle.dump(all_keypoints, f)

print("处理完成！")
print("视频输出：", output_video_path)
print("关键点数据：", output_pkl_path)