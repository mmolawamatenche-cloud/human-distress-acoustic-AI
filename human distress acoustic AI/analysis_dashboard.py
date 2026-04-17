from scipy.io import wavfile
from scipy.signal import spectrogram
import matplotlib.pyplot as plt
import numpy as np

# ===== FILE PATH =====
file_path = "test_recording.wav"

# ===== LOAD AUDIO =====
sr, data = wavfile.read(file_path)

# Convert to mono if stereo
if len(data.shape) > 1:
    data = data.mean(axis=1)

# Normalize
data = data / np.max(np.abs(data))

# ===== TIME AXIS =====
time = np.linspace(0, len(data)/sr, num=len(data))

# ===== FEATURE EXTRACTION =====
# Simple energy (loudness)
energy = np.sum(data**2)

# Zero Crossing Rate (how noisy/rapid)
zcr = np.mean(np.abs(np.diff(np.sign(data))))

# ===== CLASS SIMULATION (BEGINNER AI LOGIC) =====
# This is temporary logic before real AI training
if energy > 0.05 and zcr > 0.1:
    label = "Choking / Distress"
elif energy > 0.02:
    label = "Cough / Mild Distress"
else:
    label = "Normal"

# ===== WAVEFORM (LINE GRAPH) =====
plt.figure()
plt.plot(time, data)
plt.title("Waveform (Line Graph)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.savefig("waveform.png")
print("Waveform saved as waveform.png")

# ===== BAR GRAPH =====
features = ["Energy", "ZCR"]
values = [energy, zcr]

plt.figure()
plt.bar(features, values)
plt.title("Audio Feature Bar Graph")
plt.ylabel("Value")
plt.savefig("bar_graph.png")
print("Bar graph saved as bar_graph.png")

# ===== PIE CHART =====
labels = ["Normal", "Cough", "Distress"]

# Fake probabilities (for now)
if label == "Choking / Distress":
    sizes = [10, 20, 70]
elif label == "Cough / Mild Distress":
    sizes = [20, 60, 20]
else:
    sizes = [80, 10, 10]

plt.figure()
plt.pie(sizes, labels=labels, autopct='%1.1f%%')
plt.title("Detected Sound Probability")
plt.savefig("pie_chart.png")
print("Pie chart saved as pie_chart.png")

# ===== SPECTROGRAM =====
f, t, Sxx = spectrogram(data, fs=sr)

plt.figure()
plt.pcolormesh(t, f, 10*np.log10(Sxx))
plt.ylabel('Frequency [Hz]')
plt.xlabel('Time [sec]')
plt.title('Spectrogram')
plt.colorbar(label='dB')
plt.savefig("spectrogram.png")
print("Spectrogram saved as spectrogram.png")

# ===== FINAL OUTPUT =====
print("Detected Sound:", label)