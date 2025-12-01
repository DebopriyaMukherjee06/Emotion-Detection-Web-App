from deepface import DeepFace
import sys

def analyze_image(path):
    result = DeepFace.analyze(img_path=path, actions=['emotion'], enforce_detection=False)
    print("Dominant Emotion:", result[0]['dominant_emotion'])

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python app/main.py image.jpg")
    else:
        analyze_image(sys.argv[1])