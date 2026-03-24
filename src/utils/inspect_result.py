from pathlib import Path
import pickle
import cv2

root = Path(__file__).resolve().parents[1]
pkl_path = root / "skeleton_data" / "result.pkl"
video_path = root / "output_video" / "result.mp4"

with open(pkl_path, "rb") as f:
    data = pickle.load(f)

print("总帧数:", len(data))
print("第一帧人数:", len(data[0]) if len(data) > 0 else 0)
if len(data) > 0 and len(data[0]) > 0:
    print("第一人关键点 shape:", data[0][0].shape)

cap = cv2.VideoCapture(str(video_path))
print("视频可打开:", cap.isOpened())
if cap.isOpened():
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print("视频帧数:", frame_count)
    print("视频FPS:", fps)
cap.release()