🧠 Brain Tumor MRI Detection with YOLOv8
A deep learning pipeline for detection and classification of brain tumors in MRI images.
Utilizes state-of-the-art YOLOv8 and an interactive Streamlit web app for real-time inference and visualization.

🚀 Project Overview
This project enables:

Object detection and classification of four tumor types: Glioma, Meningioma, Pituitary, and No Tumor from MRI scans

Fully automated training, validation, and visualization with Ultralytics YOLOv8

Modern web interface where users can upload MRI images and instantly receive predictions with bounding boxes and class labels

📋 Features
YOLOv8-based model for fast and accurate tumor localization

Data preprocessing scripts for compatible folder structure and flattening

Visualization scripts for bounding boxes, confusion matrices, and training metrics

One-click web inference using Streamlit

Modular Python code for training, validation, and result interpretation

🗂️ Folder Structure
text
|.
├── mri-for-brain-tumor-with-bounding-boxe/
│   ├── Train/
│   ├── Val/
│   ├── Test/
│   └── dataset.yaml
├── runs/
│   └── detect/
│       └── mri-for-brain-tumor-with-bounding-boxe/
│           ├── weights/
│           │   └── best.pt
│           ├── results.csv
│           └── *.jpg, *.png (validation batches, confusion matrices)
├── app.py                  # Streamlit web app
├── train_yolo.py           # Training script
├── flatten_dataset.py      # Data organization script
├── plot_validation_and_metrics.py # Analytics & plots
├── requirements.txt
└── README.md
🏁 Setup & Installation
Clone the repository

bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
Install dependencies

bash
pip install -r requirements.txt
Prepare your dataset

Download and extract your MRI data into the mri-for-brain-tumor-with-bounding-boxe directory

Run python flatten_dataset.py to organize as required by YOLOv8

Train the model (optional, if you wish to retrain)

bash
python train_yolo.py
Launch the Streamlit app for user-friendly inference:

bash
streamlit run app.py
🧑💻 Usage
Navigate to http://localhost:8501 after running the Streamlit app

Upload any brain MRI image (JPG, PNG, BMP, TIFF, etc.)

Run detection to view tumor type(s), localization (bounding boxes), and model confidence

Analyze training logs and results with included plotting scripts

🔎 Example Screenshots
<img width="553" height="764" alt="image" src="https://github.com/user-attachments/assets/2ff03ec1-8e7c-4d02-bc42-fe3eb3c7e3fe" />
<img width="552" height="743" alt="image" src="https://github.com/user-attachments/assets/54cac7c2-4815-451c-9ffe-e55a892ca3db" />
<img width="552" height="780" alt="image" src="https://github.com/user-attachments/assets/892ca662-738a-41dc-a7e8-f33c104ea2b4" />
<img width="562" height="745" alt="image" src="https://github.com/user-attachments/assets/90d31a84-2e5f-4216-9a04-fe5159efaf80" />
<img width="766" height="428" alt="image" src="https://github.com/user-attachments/assets/ea0878d5-733c-4e30-9168-821e9a7c089a" />
<img width="1101" height="631" alt="image" src="https://github.com/user-attachments/assets/3fec45bf-5d51-455c-9cad-6f5af23dcec2" />
<img width="1107" height="648" alt="image" src="https://github.com/user-attachments/assets/b689597e-d0aa-4715-a598-e668e02afffa" />
<img width="1489" height="1475" alt="image" src="https://github.com/user-attachments/assets/96b8cdc5-ece2-4810-bc3c-ef3c9cb3ad79" />
<img width="1046" height="814" alt="image" src="https://github.com/user-attachments/assets/94617bdf-7ad0-4299-af69-236f9e973c0c" />
<img width="1046" height="814" alt="image" src="https://github.com/user-attachments/assets/b739a82f-e20b-4820-a441-addf0f294622" />
<img width="1489" height="1319" alt="image" src="https://github.com/user-attachments/assets/310a7dfc-7da8-4bb4-a01e-d472138ffecb" />
<img width="1489" height="1354" alt="image" src="https://github.com/user-attachments/assets/f0b16f1f-f8d4-4022-8dfe-21dc6e17b9d5" />
<img width="1489" height="1365" alt="image" src="https://github.com/user-attachments/assets/432ca433-5f52-4841-b67b-360aea1d68e5" />
<img width="1489" height="1319" alt="image" src="https://github.com/user-attachments/assets/3f7624fa-d4a7-4928-9b80-0212b1b07582" />

📊 Metrics & Evaluation
Confusion matrices, training curves, and prediction–label visualizations available in runs/detect/mri-for-brain-tumor-with-bounding-boxe/

Use analytics scripts for deeper model inspection

🧩 Dependencies
All in requirements.txt:

ultralytics (YOLOv8)

streamlit

opencv-python-headless

pillow

numpy

scikit-learn

matplotlib

seaborn

📝 License
This project is released under the MIT License—see LICENSE.

🤝 Acknowledgements
Ultralytics YOLO

Open Brain MRI datasets (e.g., Kaggle)

Streamlit for easy ML UI development







