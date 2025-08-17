import os
from PIL import Image
import matplotlib.pyplot as plt

class_Names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
base_path = r'C:\Users\hp\Desktop\id_tumor detection'

pituitary_images_dir = os.path.join(base_path, 'Train', 'Pituitary', 'images')
pituitary_labels_dir = os.path.join(base_path, 'Train', 'Pituitary', 'labels')

train_images = os.listdir(pituitary_images_dir)

fig, axs = plt.subplots(3, 3, figsize=(15, 15))
fig.subplots_adjust(hspace=0.35, wspace=0.2, top=0.88)

for i in range(9):
    row, col = divmod(i, 3)
    ax = axs[row, col]
    img_path = os.path.join(pituitary_images_dir, train_images[i])
    img = Image.open(img_path).convert('L')
    ax.imshow(img, cmap='gray')
    ax.axis('off')
    ax.set_title(f"Train Image {i+1}", fontsize=16, pad=12, color='navy', weight='bold', loc='center')

    label_file_name = os.path.join(pituitary_labels_dir, f"{os.path.splitext(train_images[i])[0]}.txt")
    if os.path.exists(label_file_name):
        with open(label_file_name, 'r') as f:
            lines = f.readlines()
            for line in lines:
                class_id, x_center, y_center, width, height = map(float, line.split())
                x_center *= img.width
                y_center *= img.height
                width *= img.width
                height *= img.height
                x1 = int(x_center - width / 2)
                y1 = int(y_center - height / 2)
                ax.add_patch(plt.Rectangle((x1, y1), width, height, edgecolor='red', facecolor='none', linewidth=2))
                ax.text(
                    x1, max(0, y1-10), class_Names[int(class_id)],
                    color='red', fontsize=14, backgroundcolor='white', weight='bold', verticalalignment='bottom'
                )

fig.suptitle('Pituitary Train Images with Bounding Boxes', fontsize=22, weight='bold', y=0.98, color='darkred')
plt.show()
# This script plots the bounding boxes for pituitary tumor images in the training set.