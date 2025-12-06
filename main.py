import sys
import os

# Add yolov9 folder to path
sys.path.append(os.path.join(os.getcwd(), 'yolov9'))

import cv2
import torch
import numpy as np
from yolov9.models.common import DetectMultiBackend
from yolov9.utils.general import non_max_suppression, scale_boxes
from yolov9.utils.augmentations import letterbox
from yolov9.utils.torch_utils import select_device

# ==========================================
# 👇 SETTINGS
# ==========================================
media_folder = 'media'       # Folder containing your photos
weights_path = 'weights/best.pt'
conf_threshold = 0.4
# ==========================================

# 1. Load Model
print(f"🚀 Loading model from {weights_path}...")
device = select_device('0' if torch.cuda.is_available() else 'cpu')
model = DetectMultiBackend(weights_path, device=device)
names = model.names

# 2. Get list of all images in the folder
supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
all_files = [f for f in os.listdir(media_folder) if f.lower().endswith(supported_formats)]

if not all_files:
    print(f"❌ No images found in '{media_folder}' folder!")
    exit()

print(f"📸 Found {len(all_files)} images. Starting detection...")

# 3. Loop through every image
for file_name in all_files:
    file_path = os.path.join(media_folder, file_name)
    print(f"👉 Processing: {file_name}")

    frame = cv2.imread(file_path)
    if frame is None:
        print(f"   ⚠️ Could not open {file_name}, skipping.")
        continue

    # --- PREPROCESS ---
    img = letterbox(frame, 640, stride=32, auto=True)[0]
    img = img.transpose((2, 0, 1))[::-1]
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device).float() / 255.0
    if len(img.shape) == 3: img = img[None]

    # --- INFERENCE ---
    pred = model(img)
    pred = non_max_suppression(pred, conf_threshold, 0.45, max_det=1000)

    # --- DRAW RESULTS ---
    for det in pred:
        if len(det):
            det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], frame.shape).round()
            for *xyxy, conf, cls in reversed(det):
                label_text = f"{names[int(cls)]} {conf:.2f}"
                
                # Green for Safety, Red for NO-Safety
                color = (0, 0, 255) if "NO-" in names[int(cls)] else (0, 255, 0)
                
                p1, p2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
                cv2.rectangle(frame, p1, p2, color, 2)
                cv2.putText(frame, label_text, (p1[0], p1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # --- DISPLAY ---
    # Resize window if image is too big for screen
    screen_res = 1280, 720
    scale_width = screen_res[0] / frame.shape[1]
    scale_height = screen_res[1] / frame.shape[0]
    scale = min(scale_width, scale_height)
    
    if scale < 1:
        window_width = int(frame.shape[1] * scale)
        window_height = int(frame.shape[0] * scale)
        frame_resized = cv2.resize(frame, (window_width, window_height))
        cv2.imshow(f'Result - {file_name}', frame_resized)
    else:
        cv2.imshow(f'Result - {file_name}', frame)

    print("   ✅ Press any key for NEXT image (or 'q' to quit)")
    
    # Wait for user key press
    key = cv2.waitKey(0) 
    cv2.destroyAllWindows()
    
    if key & 0xFF == ord('q'):
        break

print("🏁 All images processed!")