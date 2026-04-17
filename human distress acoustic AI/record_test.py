import numpy as np
import sounddevice as sd
import wave


def record_wav(filename="test_recording.wav", duration=3, fs=44100, channels=1):
    try:
        print(f"Recording for {duration} seconds...")
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=channels, dtype="int16")
        sd.wait()

        audio = np.asarray(recording)
        if audio.ndim == 1:
            audio = audio[:, np.newaxis]

        with wave.open(filename, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(audio.tobytes())

        print(f"Recording saved as {filename}")
        return filename
    except Exception as exc:
        print("Recording failed:", exc)
        raise


if __name__ == "__main__":
    record_wav()