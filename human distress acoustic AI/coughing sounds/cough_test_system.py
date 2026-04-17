import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, spectrogram
import matplotlib.pyplot as plt

# ===== FILTER FUNCTION =====
def bandpass_filter(data, lowcut=300, highcut=3400, fs=22050, order=5):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data)

# ===== PATH =====
folder_path = "human distress acoustic AI/sounds/cough"

energies = []
zcrs = []
file_names = []

# ===== LOOP =====
for file in os.listdir(folder_path):
    if file.endswith(".wav"):
        file_path = os.path.join(folder_path, file)

        try:
            sr, data = wavfile.read(file_path)

            # Convert to mono
            if len(data.shape) > 1:
                data = data.mean(axis=1)

            # ===== ORIGINAL COPY =====
            original_data = data.copy()

            # ===== APPLY FILTER =====
            filtered_data = bandpass_filter(data, fs=sr)

            # Normalize
            filtered_data = filtered_data / np.max(np.abs(filtered_data))

            # Time axis
            time = np.linspace(0, len(filtered_data)/sr, num=len(filtered_data))

            # ===== FEATURES =====
            energy = np.sum(filtered_data**2)
            zcr = np.mean(np.abs(np.diff(np.sign(filtered_data))))

            energies.append(energy)
            zcrs.append(zcr)
            file_names.append(file)

            # ===== GRAPH 1: ORIGINAL VS FILTERED =====
            plt.figure()
            plt.plot(time, original_data, label="Original")
            plt.plot(time, filtered_data, label="Filtered")
            plt.title(f"Original vs Filtered: {file}")
            plt.legend()
            plt.show()

            # ===== GRAPH 2: WAVEFORM =====
            plt.figure()
            plt.plot(time, filtered_data)
            plt.title(f"Filtered Waveform: {file}")
            plt.xlabel("Time")
            plt.ylabel("Amplitude")
            plt.show()

            # ===== GRAPH 3: SPECTROGRAM =====
            f, t, Sxx = spectrogram(filtered_data, fs=sr)

            plt.figure()
            plt.pcolormesh(t, f, 10*np.log10(Sxx))
            plt.title(f"Filtered Spectrogram: {file}")
            plt.ylabel("Frequency")
            plt.xlabel("Time")
            plt.colorbar()
            plt.show()

        except Exception as e:
            print(f"Error with {file}: {e}")

# ===== BAR GRAPH =====
plt.figure()
plt.bar(file_names, energies)
plt.title("Cough Energy Comparison")
plt.xticks(rotation=45)
plt.show()

# ===== LINE GRAPH =====
plt.figure()
plt.plot(file_names, zcrs, marker='o')
plt.title("Cough Sharpness (ZCR)")
plt.xticks(rotation=45)
plt.show()

# ===== PIE CHART =====
total_energy = sum(energies)
sizes = [e / total_energy for e in energies]

plt.figure()
plt.pie(sizes, labels=file_names, autopct='%1.1f%%')
plt.title("Energy Distribution of Cough Sounds")
plt.show()