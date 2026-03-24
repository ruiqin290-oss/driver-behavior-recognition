import os
import re
import ssl
import zipfile
import urllib.request
import urllib.parse

# 全局关闭 HTTPS 证书校验
ssl._create_default_https_context = ssl._create_unverified_context

base = r"C:\Users\QinRui\project\weizmann"
zip_dir = os.path.join(base, "raw_videos", "zips")
video_dir = os.path.join(base, "raw_videos", "videos")

for p in [
    zip_dir,
    video_dir,
    os.path.join(base, "annotations"),
    os.path.join(base, "skeleton_raw"),
    os.path.join(base, "mmaction2_data"),
    os.path.join(base, "output_video"),
]:
    os.makedirs(p, exist_ok=True)

page_url = "https://www.wisdom.weizmann.ac.il/~vision/SpaceTimeActions.html"

print("Opening page:", page_url)
html = urllib.request.urlopen(page_url, timeout=30).read().decode("utf-8", errors="ignore")

links = re.findall(r'href=[\'"]([^\'"]+\.zip)[\'"]', html, flags=re.I)
links = sorted(set(urllib.parse.urljoin(page_url, x) for x in links))

# 只保留主数据集动作包，先不下 backgrounds / robust_* 这些扩展包
keep_names = {
    "bend.zip", "jack.zip", "jump.zip", "pjump.zip", "run.zip",
    "side.zip", "skip.zip", "walk.zip", "wave1.zip", "wave2.zip"
}
links = [u for u in links if os.path.basename(urllib.parse.urlparse(u).path) in keep_names]

if not links:
    print("No target zip links found.")
    raise SystemExit(1)

print("\nFound target zip files:")
for url in links:
    print("  ", url)

for url in links:
    fname = os.path.basename(urllib.parse.urlparse(url).path)
    out_path = os.path.join(zip_dir, fname)
    if os.path.exists(out_path):
        print(f"[Skip] {fname}")
        continue

    print(f"[Download] {fname}")
    with urllib.request.urlopen(url, timeout=60) as resp, open(out_path, "wb") as f:
        f.write(resp.read())

print("\nExtracting zip files...")
for fname in os.listdir(zip_dir):
    if fname.lower().endswith(".zip"):
        zpath = os.path.join(zip_dir, fname)
        print(f"[Extract] {fname}")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(video_dir)

print("\nDone.")
print("Zip dir   :", zip_dir)
print("Video dir :", video_dir)