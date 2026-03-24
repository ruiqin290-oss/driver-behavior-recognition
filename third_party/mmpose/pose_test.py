import cv2
import onnxruntime as ort
from rtmlib import Wholebody, draw_skeleton

print("ORT version:", ort.__version__)
print("Available providers:", ort.get_available_providers())
print("Device:", ort.get_device())

img = cv2.imread("test.jpg")
if img is None:
    raise FileNotFoundError("未找到 test.jpg")

model = Wholebody(
    device="cuda",
    backend="onnxruntime"
)

keypoints, scores = model(img)
vis = draw_skeleton(img, keypoints, scores)

cv2.imwrite("result.jpg", vis)
