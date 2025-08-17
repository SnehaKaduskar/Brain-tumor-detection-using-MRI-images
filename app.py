import streamlit as st
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO

# Path to your best weights
BEST_WEIGHTS_PATH = r'C:\Users\hp\Desktop\id_tumor detection\runs\detect\mri-for-brain-tumor-with-bounding-boxe\weights\best.pt'

st.set_page_config(page_title="Brain Tumor MRI Detector", layout="centered")
st.title("🧠 MRI Brain Tumor Detection")
st.write("Upload an MRI image and instantly detect tumor type: **Glioma**, **Meningioma**, **Pituitary**, or **No Tumor**.")

uploaded_file = st.file_uploader("Upload MRI Image", type=['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'])

if uploaded_file:
    img = Image.open(uploaded_file).convert('RGB')
    img_np = np.array(img)

    st.image(img, caption='Uploaded Image', use_column_width=True)
    st.info("Click 'Run Tumor Detection' to analyze this image.")

    if st.button("Run Tumor Detection"):
        with st.spinner("Running YOLOv8 model..."):
            model = YOLO(BEST_WEIGHTS_PATH)
            results = model.predict(img_np)
            result = results[0]
            boxes = result.boxes
            names = result.names

            img_annotated = img_np.copy()
            out_labels = []

            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy.tolist())
                conf = box.conf.tolist()
                class_id = int(box.cls.tolist())
                label = names[class_id]
                out_labels.append((label, conf))
                # Bounding box
                cv2.rectangle(img_annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Label
                cv2.putText(img_annotated, f"{label} ({conf:.2f})", (x1, y1-10 if y1 > 20 else y1+15), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 55, 55), 2, cv2.LINE_AA)

            st.image(img_annotated, caption='Detection Result', use_column_width=True)
            
            if out_labels:
                st.success("Detection complete! Tumor(s) found:")
                for i, (label, conf) in enumerate(out_labels, 1):
                    st.write(f"**{i}. {label}**  (Confidence: {conf:.2f})")
            else:
                st.warning("No tumor detected in this MRI image.")

                