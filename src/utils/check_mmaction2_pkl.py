from pathlib import Path
import pickle

root = Path(__file__).resolve().parents[1]
pkl_path = root / "skeleton_data" / "result_mmaction2.pkl"

with open(pkl_path, "rb") as f:
    data = pickle.load(f)

print(data.keys())
print(data["split"])
ann = data["annotations"][0]
print("frame_dir:", ann["frame_dir"])
print("total_frames:", ann["total_frames"])
print("label:", ann["label"])
print("keypoint shape:", ann["keypoint"].shape)
print("keypoint_score shape:", ann["keypoint_score"].shape)