from scipy.io import wavfile
import matplotlib.pyplot as plt
import numpy as np

# Load file
file_path = "test_recording.wav"
sr, data = wavfile.read(file_path)

# Convert to mono if stereo
if len(data.shape) > 1:
    data = data.mean(axis=1)

# Plot waveform
plt.figure(figsize=(10, 3))
plt.plot(np.linspace(0, len(data)/sr, num=len(data)), data)
plt.title("Waveform of the sound")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.show()
