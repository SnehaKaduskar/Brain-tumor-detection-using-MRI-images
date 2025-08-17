import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
from ultralytics import YOLO
from sklearn.utils import shuffle

# -- Set your base and run directories
base_path = r'C:\Users\hp\Desktop\id_tumor detection'
run_dir_val = base_path + r'\runs\detect\val'
run_dir_test = base_path + r'\runs\detect\val2'
run_dir_model = base_path + r'\runs\detect\mri-for-brain-tumor-with-bounding-boxe'

# -- Show validation confusion matrix
img = mpimg.imread(run_dir_val + r'\confusion_matrix.png')
plt.figure(figsize=(16, 10))
plt.imshow(img)
plt.axis('off')
plt.title("Confusion Matrix on Validation Images", fontsize=16)
plt.show()

# -- Show test confusion matrix
img = mpimg.imread(run_dir_test + r'\confusion_matrix.png')
plt.figure(figsize=(16, 10))
plt.imshow(img)
plt.axis('off')
plt.title("Confusion Matrix on Test Images", fontsize=16)
plt.show()

# --- Define the ODImage function for visualizing predictions and ground truths
model = YOLO(run_dir_model + r'\weights\best.pt')

def ODImage(src_dir, image):
    img_path = os.path.join(src_dir, image)
    yolo_outputs = model.predict(img_path)
    output = yolo_outputs[0]
    box = output.boxes
    names = output.names
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # -- Load Ground Truth
    gt_boxes = []
    label_file = image.rsplit('.', 1) + '.txt'
    label_path = os.path.join(src_dir.replace('images', 'labels'), label_file)
    if os.path.exists(label_path):
        h, w, _ = img.shape
        with open(label_path, 'r') as f:
            for line in f:
                cls, xc, yc, bw, bh = map(float, line.strip().split())
                label_true = names[int(cls)]
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)
                gt_boxes.append((x1, y1, x2, y2, label_true))
    # -- Predictions
    for j in range(len(box)):
        label_pred = names[int(box.cls[j].item())]
        x1, y1, x2, y2 = map(int, box.xyxy[j].tolist())
        conf = np.round(box.conf[j].item(), 2)
        pred_text = f"Pred: {label_pred} ({conf})"
        cv2.putText(img_rgb, pred_text, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
    # -- Ground Truth
    for (x1, y1, x2, y2, label_true) in gt_boxes:
        true_text = f"True: {label_true}"
        cv2.putText(img_rgb, true_text, (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return img_rgb

# -- Function to visualize predictions for a given test class
def visualize_test_preds(class_name):
    image_dir = os.path.join(base_path, 'mri-for-brain-tumor-with-bounding-boxe', 'Test', class_name, 'images')
    img_paths = os.listdir(image_dir)
    img_paths = shuffle(img_paths)
    plt.figure(figsize=(15, 16))
    plt.suptitle(f'Predicted {class_name} Images', fontsize=20, y=0.92)
    for i in range(min(15, len(img_paths))):
        img_vis = ODImage(image_dir, img_paths[i])
        plt.subplot(3, 5, i+1)
        plt.imshow(img_vis)
        plt.axis('off')
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

for tumor_type in ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']:
    visualize_test_preds(tumor_type)
# -- Visualize predictions for all test classes
