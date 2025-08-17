import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd
import seaborn as sns

base_path = r'C:\Users\hp\Desktop\id_tumor detection'
run_dir = base_path + r'\runs\detect\mri-for-brain-tumor-with-bounding-boxe'

# Plot validation batch 2 (labels vs prediction)
img1 = mpimg.imread(run_dir + r'\val_batch2_labels.jpg')
img2 = mpimg.imread(run_dir + r'\val_batch2_pred.jpg')

plt.figure(figsize=(20, 12))
plt.subplot(1, 2, 1)
plt.imshow(img1)
plt.title('Ground Truth Labels', fontsize=20)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(img2)
plt.title('Predicted Boxes', fontsize=20)
plt.axis('off')

plt.suptitle('Validation Batch 2', fontsize=24)
plt.tight_layout()
plt.subplots_adjust(top=0.95)
plt.show()

# Load results CSV and plot YOLO training curves
df = pd.read_csv(run_dir + r'\results.csv')
df.columns = df.columns.str.strip()

fig, axs = plt.subplots(nrows=5, ncols=2, figsize=(15, 15))

sns.lineplot(x='epoch', y='train/box_loss', data=df, ax=axs[0,0])
sns.lineplot(x='epoch', y='train/cls_loss', data=df, ax=axs[0,1])
sns.lineplot(x='epoch', y='train/dfl_loss', data=df, ax=axs[1,0])
sns.lineplot(x='epoch', y='metrics/precision(B)', data=df, ax=axs[1,1])
sns.lineplot(x='epoch', y='metrics/recall(B)', data=df, ax=axs[2,0])
sns.lineplot(x='epoch', y='metrics/mAP50(B)', data=df, ax=axs[2,1])
sns.lineplot(x='epoch', y='metrics/mAP50-95(B)', data=df, ax=axs[3,0])
sns.lineplot(x='epoch', y='val/box_loss', data=df, ax=axs[3,1])
sns.lineplot(x='epoch', y='val/cls_loss', data=df, ax=axs[4,0])
sns.lineplot(x='epoch', y='val/dfl_loss', data=df, ax=axs[4,1])

axs[0,0].set(title='Train Box Loss')
axs[0,1].set(title='Train Class Loss')
axs[1,0].set(title='Train DFL Loss')
axs[1,1].set(title='Metrics Precision (B)')
axs[2,0].set(title='Metrics Recall (B)')
axs[2,1].set(title='Metrics mAP50 (B)')
axs[3,0].set(title='Metrics mAP50-95 (B)')
axs[3,1].set(title='Validation Box Loss')
axs[4,0].set(title='Validation Class Loss')
axs[4,1].set(title='Validation DFL Loss')

# Add global figure title
plt.suptitle('Training Metrics and Loss', fontsize=24)
plt.subplots_adjust(top=0.92)  # Make space for suptitle
plt.tight_layout()
plt.show()
# Save the figure
fig.savefig(run_dir + r'\training_metrics_and_loss.png')
