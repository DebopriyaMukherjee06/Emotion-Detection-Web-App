import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace
import time

st.set_page_config(page_title="Emotion Detection", layout="wide")

# ---------------------------
# CSS (apply to correct Streamlit wrappers)
# ---------------------------
page_style = """
<style>
/* apply dark gradient to the main app container */
.stApp {
  background: linear-gradient(135deg,#0b1220,#1a2028);
  color: #fff;
}

/* Hide the top menu + footer to give more horizontal room (optional) */
header { visibility: hidden; }
footer { visibility: hidden; }

/* Force columns container to not wrap and allow shrinking */
section.main > div[role="region"] > div[role="group"] > div {
  display: flex;
  flex-wrap: nowrap !important;
  gap: 20px;
  align-items: start;
}

/* Make each Streamlit column flexible but able to shrink */
div[data-testid="column"] {
  min-width: 0 !important;      /* allow shrink */
  flex: 0 0 auto !important;    /* do not grow to full width */
}

/* button styling */
div.stButton > button {
  color: black !important;
  font-weight: 700 !important;
  background-color: #e7e7e7 !important;
  border-radius: 10px !important;
  padding: 10px 18px !important;
  border: 1px solid #444 !important;
}

/* small bot image */
.bot {
  display:block;
  margin: 10px auto;
  width: 120px;
  filter: drop-shadow(0 6px 18px rgba(0,230,172,0.4));
}

/* result box small fixed width */
.result-box {
  background: rgba(255,255,255,0.04);
  padding: 18px;
  border-radius: 12px;
  text-align: center;
  max-width: 320px;
  min-width: 220px;
  margin: 0 auto;
}

/* emoji size inside result */
.emoji { font-size: 48px; margin-bottom: 6px; }

/* image caption color */
figcaption { color: #bdbdbd; text-align:center; margin-top:6px; font-size:13px; }

/* ensure camera_input & file_uploader width don't force wrap */
.stFileUploader, .stCamera {
  width: 100% !important;
}
</style>
"""
st.markdown(page_style, unsafe_allow_html=True)

# ---------------------------
# static resources
# ---------------------------
BOT_URL = "https://cdn-icons-png.flaticon.com/512/4712/4712109.png"

emoji_map = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😠",
    "fear": "😱",
    "surprise": "😮",
    "disgust": "🤢",
    "neutral": "😐"
}

st.markdown("<h1 style='text-align:center; color:#00e6ac; margin-bottom:6px;'>Emotion Detection using DeepFace</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#b9c1c7; margin-top:-8px;'>Upload an image or use webcam — result appears on the right</p>", unsafe_allow_html=True)

# ---------------------------
# buttons (centered)
# ---------------------------
st.markdown("<div style='display:flex; justify-content:center; gap:18px; margin:18px 0;'>", unsafe_allow_html=True)
col_a, col_b = st.columns([1,1])
with col_a:
    if st.button("📤 Upload Image", key="btn_upload"):
        st.session_state.mode = "image"
with col_b:
    if st.button("📷 Webcam", key="btn_webcam"):
        st.session_state.mode = "webcam"
st.markdown("</div>", unsafe_allow_html=True)

# init session state mode
if "mode" not in st.session_state:
    st.session_state.mode = None

# ---------------------------
# IMAGE MODE
# ---------------------------
if st.session_state.get("mode") == "image":
    uploaded = st.file_uploader("Upload an image (jpg/png)", type=["jpg","jpeg","png"])
    if uploaded is not None:
        # read image
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        # detect faces and draw boxes (safely)
        try:
            faces = DeepFace.extract_faces(img, enforce_detection=False)
            # faces is list of dicts; draw all
            if faces:
                for f in faces:
                    area = f.get("facial_area", None)
                    if area:
                        x, y, w, h = area["x"], area["y"], area["w"], area["h"]
                        cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,0), 2)
        except Exception:
            pass

        # prepare result (perform analyze once, reuse)
        try:
            with st.spinner("🤖 Detecting emotion..."):
                time.sleep(0.9)
                result = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)
                emo = result[0]["dominant_emotion"]
        except Exception as e:
            emo = None
            st.error("Emotion detection failed.")
            st.write(e)

        # three-column fixed layout (image | bot | result)
        col1, col_mid, col2 = st.columns([1.1, 0.35, 0.9])

        # left: image (reduced width)
        with col1:
            st.image(img, channels="BGR", width=240)
            st.markdown("<figcaption>Detected Face</figcaption>", unsafe_allow_html=True)

        # mid: bot
        with col_mid:
            st.markdown(f"<img class='bot' src='{BOT_URL}'/>", unsafe_allow_html=True)

        # right: result box (small, fixed max-width via CSS)
        with col2:
            if emo:
                emoji = emoji_map.get(emo, "🙂")
                st.markdown(f"<div class='result-box'><div class='emoji'>{emoji}</div><div style='font-weight:700; color:#fff;'>{emo.upper()}</div></div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-box'>No emotion detected</div>", unsafe_allow_html=True)

# ---------------------------
# WEBCAM MODE
# ---------------------------
# ------------------ REPLACE webcam section WITH THIS ------------------
elif st.session_state.get("mode") == "webcam":
    st.info("Take a photo using your webcam (better lighting improves accuracy)")
    picture = st.camera_input("Camera")

    if picture is not None:
        # read full-res image
        file_bytes = np.frombuffer(picture.getvalue(), np.uint8)
        full_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)  # BGR

        # Make a copy for drawing boxes (use BGR for display)
        img_display = full_img.copy()

        # Load Haar cascade (bundled with OpenCV)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # Convert to gray for detection
        gray = cv2.cvtColor(full_img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        # If no faces found, try a more permissive detection
        if len(faces) == 0:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(40, 40))

        face_crop_for_analysis = None
        if len(faces) > 0:
            # choose largest face (area)
            faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
            (x, y, w, h) = faces[0]

            # enlarge box slightly for better context (clamp to image bounds)
            pad = int(0.25 * min(w, h))
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(full_img.shape[1], x + w + pad)
            y2 = min(full_img.shape[0], y + h + pad)

            # draw bounding box on display copy
            cv2.rectangle(img_display, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # crop full-res face for analysis (use BGR -> convert to RGB before DeepFace)
            face_crop = full_img[y1:y2, x1:x2].copy()
            face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            face_crop_for_analysis = face_crop_rgb
        else:
            # no face found — we'll still try analyzing the full image (less ideal)
            face_crop_for_analysis = cv2.cvtColor(full_img, cv2.COLOR_BGR2RGB)

        # prepare a small preview to display (resize for UI)
        preview = cv2.resize(img_display, (220, 160))

        # layout: image | bot | result
        col1, col_mid, col2 = st.columns([1.1, 0.35, 0.9])

        with col1:
            st.image(preview, channels="BGR", caption="Webcam Preview (bounding box shown where detected)")

        with col_mid:
            st.markdown(f"<img class='bot' src='{BOT_URL}' width='110'/>", unsafe_allow_html=True)

        with col2:
            with st.spinner("🤖 Analyzing face (using cropped full-resolution face)..."):
                time.sleep(0.6)
                try:
                    # DeepFace expects RGB arrays if using face detectors like MTCNN under the hood
                    # Pass the cropped RGB face (or full RGB image as fallback)
                    result = DeepFace.analyze(face_crop_for_analysis, actions=['emotion'], enforce_detection=True)

                    # DeepFace return type may be dict or list depending on version; handle both
                    if isinstance(result, list):
                        res = result[0]
                    else:
                        res = result

                    dominant = res.get("dominant_emotion") or res.get("dominant_emotion", "Unknown")
                    emotions = res.get("emotion") or res.get("emotions") or {}

                    emoji = emoji_map.get(dominant, "🙂")

                    # display result box
                    st.markdown(
                        f"<div class='result-box'><div class='emoji'>{emoji}</div><div style='font-weight:700; color:#fff;'>{dominant.upper()}</div></div>",
                        unsafe_allow_html=True
                    )

                    # show emotion probabilities as bar chart
                    if isinstance(emotions, dict) and len(emotions) > 0:
                        # convert dict to two lists for display
                        labels = list(emotions.keys())
                        values = [emotions[k] for k in labels]
                        # Show as a simple horizontal bar (matplotlib or st.bar_chart)
                        import pandas as pd
                        df = pd.DataFrame({"emotion": labels, "score": values})
                        df = df.set_index("emotion")
                        st.bar_chart(df)

                except Exception as e:
                    st.error("Emotion analysis failed. Try again with better lighting / frontal face.")
                    st.write(str(e))

# ---------------------------
# fallback / initial screen
# ---------------------------
else:
    st.markdown("<div style='height:180px;'></div>", unsafe_allow_html=True)
    st.info("Choose Upload Image or Webcam to begin.")