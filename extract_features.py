import librosa
import numpy as np
import os

X = []
y = []

emotion_map = {
    "01": "neutral",   # neutral
    "02": "neutral",   # calm → neutral
    "03": "happy",     # happy
    "04": "sad",       # sad
    "05": "angry",     # angry
    "06": "angry"      # fearful → angry
}


for root, dirs, files in os.walk("dataset"):
    for file in files:
        if file.endswith(".wav"):
            parts = file.split("-")
            emotion_code = parts[2]
            emotion = emotion_map.get(emotion_code)

            if emotion is None:
                continue

            path = os.path.join(root, file)
            audio, sr = librosa.load(path, duration=3)

            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc.T, axis=0)

            X.append(mfcc_mean)
            y.append(emotion)

X = np.array(X)
y = np.array(y)

np.save("X.npy", X)
np.save("y.npy", y)

print("✅ Features extracted")
print("X shape:", X.shape)
print("y shape:", y.shape)
