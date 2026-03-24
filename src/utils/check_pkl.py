from pathlib import Path
import pickle

root = Path(__file__).resolve().parents[1]
pkl_path = root / "skeleton_data" / "result.pkl"

with open(pkl_path, "rb") as f:
    data = pickle.load(f)

print("总帧数:", len(data))
print("第一帧人数:", len(data[0]) if len(data) > 0 else 0)
if len(data) > 0 and len(data[0]) > 0:
    print("第一人关键点 shape:", data[0][0].shape)