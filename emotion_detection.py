import cv2
import numpy as np
import os
import sys
import voice_agent

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ---------------- PATH SETUP ----------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_MODEL_PATH = os.path.join(SCRIPT_DIR, "model.h5")
CASCADE_PATH = os.path.join(SCRIPT_DIR, "haarcascade_frontalface_default.xml")

emotion_labels = ["Angry", "Confused", "Excited", "Happy", "Neutral", "Sad"]

# ---------------- LOAD FACE MODEL ----------------
try:
    from keras.models import load_model
except ImportError:
    from tensorflow.keras.models import load_model

face_model = None
face_cascade = None

try:
    print("Loading face emotion model...")
    face_model = load_model(FACE_MODEL_PATH)
    print("✓ Face model loaded")
except Exception as e:
    print("❌ Failed to load face model:", e)

try:
    print("Loading Haar cascade...")
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError("Cascade file invalid")
    print("✓ Cascade loaded")
except Exception as e:
    print("❌ Failed to load cascade:", e)

# ---------------- FACE EMOTION FUNCTION ----------------
def detect_face_emotion(video_source):
    if face_model is None or face_cascade is None:
        print("Face model or cascade not available")
        return "Neutral"

    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("Unable to open video source")
        return "Neutral"

    detected_emotions = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = face.reshape(1, 48, 48, 1)

            preds = face_model.predict(face, verbose=0)
            emotion = emotion_labels[np.argmax(preds)]
            detected_emotions.append(emotion)

            # Yellow box, white text
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
            cv2.putText(
                frame,
                emotion,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2
            )

        cv2.imshow("Face Emotion Detection (Press Q)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if detected_emotions:
        return max(set(detected_emotions), key=detected_emotions.count)

    return "Neutral"

# ---------------- FUSION LOGIC ----------------
def fuse_emotions(face_emotion, audio_emotion):
    if face_emotion == audio_emotion:
        return face_emotion

    priority = ["Angry", "Sad", "Confused", "Neutral", "Happy", "Excited"]
    for emo in priority:
        if emo in (face_emotion, audio_emotion):
            return emo

    return "Neutral"

# ---------------- MAIN ----------------
def main():
    try:
        print("\nMULTIMODAL EMOTION INTELLIGENCE SYSTEM")
        print("1. Real-time Camera")
        print("2. Upload Video")

        choice = input("Choose input (1 or 2): ").strip()

        if choice == "1":
            print("Starting camera (press Q to stop)...")
            face_emotion = detect_face_emotion(0)

        elif choice == "2":
            video_path = input("Enter video path or filename: ").strip()

            if not os.path.exists(video_path):
                alt = os.path.join(SCRIPT_DIR, video_path)
                if os.path.exists(alt):
                    video_path = alt
                else:
                    print("Video not found")
                    return

            face_emotion = detect_face_emotion(video_path)

        else:
            print("Invalid choice")
            return

        # -------- VOICE AGENT CALL --------
        print("\nRunning voice agent...")
        voice_result = voice_agent.detect_voice_emotion()
        audio_emotion = voice_result["final_emotion"]

        # -------- FUSION --------
        final_emotion = fuse_emotions(face_emotion, audio_emotion)

        print("\n----- RESULTS -----")
        print("Face Emotion :", face_emotion)
        print("Voice Emotion:", audio_emotion)
        print("Confidence   :", voice_result["confidence"])
        print("Reason       :", voice_result["reason"])
        print("FINAL EMOTION:", final_emotion)

    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")
    except Exception as e:
        print("Unexpected error:", e)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
