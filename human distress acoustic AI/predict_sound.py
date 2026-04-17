import argparse
import os
import numpy as np
from scipy.io import wavfile
import joblib


def extract_features(data: np.ndarray) -> tuple[float, float]:
    if data.size == 0:
        raise ValueError("Audio data is empty")

    if data.ndim > 1:
        data = data.mean(axis=1)

    max_amp = np.max(np.abs(data))
    if max_amp == 0:
        raise ValueError("Audio file contains only silence")

    data = data / max_amp
    energy = np.sum(data**2)
    zcr = np.mean(np.abs(np.diff(np.sign(data))))
    return energy, zcr


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a sound label from a WAV file")
    parser.add_argument("--model", default="distress_model.pkl", help="Path to the trained model file")
    parser.add_argument("--file", default="test_recording.wav", help="Path to the WAV file to analyze")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(
            f"Model file not found: {args.model}\n"
            "Place your trained model in the workspace or pass --model <path>"
        )

    if not os.path.exists(args.file):
        raise FileNotFoundError(
            f"Audio file not found: {args.file}\n"
            "Place a WAV file in the workspace or pass --file <path>"
        )

    model = joblib.load(args.model)
    sr, data = wavfile.read(args.file)
    energy, zcr = extract_features(data)
    prediction = model.predict([[energy, zcr]])
    print("Detected Sound:", prediction[0])


if __name__ == "__main__":
    main()
