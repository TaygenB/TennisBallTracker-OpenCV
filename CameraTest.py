import cv2
from cv2_enumerate_cameras import enumerate_cameras

print("--- Media Foundation (CAP_MSMF) ---")
for cam in enumerate_cameras(cv2.CAP_MSMF):
    print(f"Index {cam.index}: {cam.name}")

print("\n--- DirectShow (CAP_DSHOW) ---")
for cam in enumerate_cameras(cv2.CAP_DSHOW):
    print(f"Index {cam.index}: {cam.name}")
