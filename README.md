# Emotion Detection Web App

This project is a simple and interactive **Emotion Detection System** built using **Streamlit**, **DeepFace**, and **OpenCV**.  
It detects facial emotions from both **uploaded images** and **webcam snapshots**.

---

## Features

- Detects 7 emotions: **happy, sad, angry, fear, disgust, surprise, neutral**
- Works on:
  - Uploaded images
  - Webcam input
- Shows bounding boxes around detected faces
- Clean dark-themed UI
- Small animated bot assistant beside the image
- Emotion result displayed with emoji

---

## Technologies Used

- **Python**
- **Streamlit**
- **DeepFace**
- **OpenCV**
- **NumPy**

---

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
2. Run the app:
   ```bash
    streamlit run app/ui_streamlit.py