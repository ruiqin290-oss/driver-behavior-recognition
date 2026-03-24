import pickle
import matplotlib.pyplot as plt

pkl_path = r"C:\Users\QinRui\project\skeleton_data\result.pkl"

with open(pkl_path, "rb") as f:
    data = pickle.load(f)

kp = data[0][0]

x = kp[:, 0]
y = kp[:, 1]

plt.figure(figsize=(6, 8))
plt.scatter(x, y)
plt.gca().invert_yaxis()
plt.title("Frame 0")
plt.show()