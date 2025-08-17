import os
from PIL import Image
import matplotlib.pyplot as plt

base_path = r'C:\Users\hp\Desktop\id_tumor detection'
class_Names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
target_class = 'Meningioma'  # Change to desired class

images_dir = os.path.join(base_path, 'Train', target_class, 'images')
labels_dir = os.path.join(base_path, 'Train', target_class, 'labels')

train_images = os.listdir(images_dir)

fig, axs = plt.subplots(3, 3, figsize=(12, 12))
fig.subplots_adjust(hspace=0.4, wspace=0.2)

for i in range(9):
    row, col = divmod(i, 3)
    ax = axs[row, col]
    img_path = os.path.join(images_dir, train_images[i])
    img = Image.open(img_path).convert('L')
    ax.imshow(img, cmap='gray')
    ax.axis('off')
    ax.set_title(f"Train Image {i+1}", fontsize=15, pad=14, color='black')

    label_file_name = os.path.join(labels_dir, f"{os.path.splitext(train_images[i])[0]}.txt")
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
                    x1, max(0, y1-12), class_Names[int(class_id)],
                    color='white', fontsize=13, backgroundcolor='red',
                    weight='bold', verticalalignment='bottom'
                )


fig.suptitle('Meningioma Train Images with Bounding Boxes', fontsize=22, weight='bold', y=0.98, color='darkred')
plt.show()
