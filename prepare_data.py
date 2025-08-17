import shutil
import os

# Define source and destination directory
dst = r'C:\Users\hp\Desktop\id_tumor detection'

# Classes in dataset
labels = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# Create directory structure for Test
for label in labels:
    os.makedirs(os.path.join(dst, 'Test', label, 'images'), exist_ok=True)
    os.makedirs(os.path.join(dst, 'Test', label, 'labels'), exist_ok=True)

# Function to remove mismatched images: images with no corresponding label
def remove_misMatch_images(src_dir):
    images_dir = os.path.join(src_dir, 'images')
    labels_dir = os.path.join(src_dir, 'labels')
    train_images = os.listdir(images_dir)
    train_labels = os.listdir(labels_dir)

    misMatch_images = []
    for img in train_images:
        base = os.path.splitext(img)[0]
        label_file = base + '.txt'
        if label_file not in train_labels:
            misMatch_images.append(img)
    if misMatch_images:
        print(f"Mismatch found in {src_dir}: {misMatch_images}")
        for img in misMatch_images:
            img_path = os.path.join(images_dir, img)
            if os.path.exists(img_path):
                os.remove(img_path)

# Remove mismatched images from validation sets
for label in labels:
    val_dir = os.path.join(dst, 'Val', label)
    remove_misMatch_images(val_dir)

print("Number of images in each set:")

for label in labels:
    train_count = len(os.listdir(os.path.join(dst, 'Train', label, 'images')))
    val_count = len(os.listdir(os.path.join(dst, 'Val', label, 'images')))
    test_count = len(os.listdir(os.path.join(dst, 'Test', label, 'images')))
    print(f"{label} Train: {train_count}   Val: {val_count}   Test: {test_count}")
    print('*' * 50)
