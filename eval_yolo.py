from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# Path to best model and dataset yaml
base_path = r'C:\Users\hp\Desktop\id_tumor detection'
run_dir = base_path + r'\runs\detect\mri-for-brain-tumor-with-bounding-boxe'
best_model = YOLO(run_dir + r'\weights\best.pt')

metrics = best_model.val(
    data=base_path + r'\mri-for-brain-tumor-with-bounding-boxe\dataset.yaml',
    split="val",
    plots=True
)

# Show label/prediction preview for batch 0
img1 = mpimg.imread(run_dir + r'\val_batch0_labels.jpg')
img2 = mpimg.imread(run_dir + r'\val_batch0_pred.jpg')

plt.figure(figsize=(20, 12))

plt.subplot(1, 2, 1)
plt.imshow(img1)
plt.title('Ground Truth Labels', fontsize=20)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(img2)
plt.title('Predicted Boxes', fontsize=20)
plt.axis('off')

plt.suptitle('Validation Batch 0', fontsize=24)
plt.tight_layout()
plt.subplots_adjust(top=0.99)
plt.show()

# Show label/prediction preview for batch 1
img1 = mpimg.imread(run_dir + r'\val_batch1_labels.jpg')
img2 = mpimg.imread(run_dir + r'\val_batch1_pred.jpg')

plt.figure(figsize=(20, 12))

plt.subplot(1, 2, 1)
plt.imshow(img1)
plt.title('Ground Truth Labels', fontsize=20)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(img2)
plt.title('Predicted Boxes', fontsize=20)
plt.axis('off')

plt.suptitle('Validation Batch 1', fontsize=24)
plt.tight_layout()
plt.subplots_adjust(top=0.95)
plt.show()

