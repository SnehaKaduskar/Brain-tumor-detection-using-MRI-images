import yaml
import os
from ultralytics import YOLO

base_path = r'C:\Users\hp\Desktop\id_tumor detection'
dataset_yaml = {
    'train': os.path.join(base_path, 'Train', 'images'),
    'val': os.path.join(base_path, 'Val', 'images'),
    'test': os.path.join(base_path, 'Test', 'images'),
    'nc': 4,
    'names': ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
}

yaml_dir = os.path.join(base_path, 'mri-for-brain-tumor-with-bounding-boxe')
os.makedirs(yaml_dir, exist_ok=True)

# Ensure all required subdirectories exist and contain images and labels
for subdir in ['Train', 'Val', 'Test']:
    subdir_path = os.path.join(yaml_dir, subdir)
    os.makedirs(subdir_path, exist_ok=True)
    images_path = os.path.join(subdir_path, 'images')
    labels_path = os.path.join(subdir_path, 'labels')
    os.makedirs(images_path, exist_ok=True)
    os.makedirs(labels_path, exist_ok=True)
    # Place your images in images_path and YOLO-format labels in labels_path
    # Make sure to add images (jpg, png, etc.) to images_path and corresponding .txt label files to labels_path before running this script.

yaml_path = os.path.join(yaml_dir, 'dataset.yaml')
with open(yaml_path, 'w') as file:
    yaml.dump(dataset_yaml, file)

model = YOLO('yolov8m.pt')
model.train(
    data=yaml_path,
    epochs=50,
    imgsz=640,
    batch=16,
    name='mri-for-brain-tumor-with-bounding-boxe'
)
