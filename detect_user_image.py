import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from tkinter import Tk, filedialog

# Path to your trained weights
best_weights_path = r'C:\Users\hp\Desktop\id_tumor detection\runs\detect\mri-for-brain-tumor-with-bounding-boxe\weights\best.pt'
model = YOLO(best_weights_path)

# Prompt user for image path or open file dialog
use_dialog = True   # Set to False if you want to use text input prompt instead

if use_dialog:
    Tk().withdraw()  # Hide the Tk root window
    img_path = filedialog.askopenfilename(
        title="Select an MRI Image",
        filetypes=[("Image files", "*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff")]
    )
    if not img_path:
        print("No image selected.")
        exit()
else:
    img_path = input('Enter full path to the image: ').strip()
    if not os.path.exists(img_path):
        print("Image not found.")
        exit()

# Predict on the selected image
results = model.predict(img_path)
result = results[0]
boxes = result.boxes
names = result.names

img = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

for j in range(len(boxes)):
    x1, y1, x2, y2 = map(int, boxes.xyxy[j].tolist())
    label_pred = names[int(boxes.cls[j].item())]
    conf = boxes.conf[j].item()
    pred_text = f"{label_pred} ({conf:.2f})"
    # Draw bounding box and label (green)
    cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img_rgb, pred_text, (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

plt.figure(figsize=(10, 10))
plt.imshow(img_rgb)
plt.axis('off')
plt.title('Tumor Detection Result')
plt.show()
