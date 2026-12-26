import sounddevice as sd
import soundfile as sf
import librosa
import numpy as np
import joblib
import os

# ---------------- CONFIG ----------------
DURATION = 4
SR = 22050
VOICE_FILE = "voice_input.wav"
MODEL_FILE = "voice_emotion_model.pkl"

# ---------------- MAIN FUNCTION ----------------
def detect_voice_emotion():
    """
    Records voice, runs ML + reasoning,
    returns final emotion and metadata
    """

    # 1. RECORD VOICE
    audio = sd.rec(
        int(DURATION * SR),
        samplerate=SR,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    sf.write(VOICE_FILE, audio, SR)

    # 2. LOAD & NORMALIZE
    y, sr = librosa.load(VOICE_FILE, duration=3)
    y = librosa.util.normalize(y)

    # 3. FEATURE EXTRACTION
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)

    energy = float(np.mean(librosa.feature.rms(y=y)))

    # 4. LOAD MODEL & PREDICT
    model = joblib.load(MODEL_FILE)

    probs = model.predict_proba(mfcc_mean)[0]
    classes = model.classes_

    predicted = classes[np.argmax(probs)]
    confidence = float(np.max(probs))

    # 5. REASONING LAYER
    final_emotion = "neutral"
    reason = "Default neutral (safety fallback)"

    if predicted == "happy" and confidence > 0.45:
        final_emotion = "happy"
        reason = "Happy detected with sufficient confidence"

    elif predicted == "sad" and confidence > 0.45:
        final_emotion = "sad"
        reason = "Sad detected with sufficient confidence"

    elif predicted == "angry" and confidence > 0.4 and energy > 0.08:
        final_emotion = "angry"
        reason = "High energy + angry acoustic pattern detected"

    # 6. RETURN RESULT
    return {
        "final_emotion": final_emotion,
        "predicted": predicted,
        "confidence": round(confidence, 2),
        "energy": round(energy, 4),
        "reason": reason
    }
