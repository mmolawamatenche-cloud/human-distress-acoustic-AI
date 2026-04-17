import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram
import matplotlib.pyplot as plt

# ===== PATH TO COUGH FOLDER =====
folder_path = "sounds/cough"

# ===== STORE RESULTS =====
energies = []
zcrs = []
file_names = []

# ===== LOOP THROUGH FILES =====
for file in os.listdir(folder_path):
    if file.endswith(".wav"):
        file_path = os.path.join(folder_path, file)

        try:
            sr, data = wavfile.read(file_path)

            # Convert to mono
            if len(data.shape) > 1:
                data = data.mean(axis=1)

            # Normalize
            data = data / np.max(np.abs(data))

            # Time axis
            time = np.linspace(0, len(data)/sr, num=len(data))

            # ===== FEATURES =====
            energy = np.sum(data**2)
            zcr = np.mean(np.abs(np.diff(np.sign(data))))

            energies.append(energy)
            zcrs.append(zcr)
            file_names.append(file)

            # ===== WAVEFORM =====
            plt.figure()
            plt.plot(time, data)
            plt.title(f"Waveform: {file}")
            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude")
            plt.show()

            # ===== SPECTROGRAM =====
            f, t, Sxx = spectrogram(data, fs=sr)

            plt.figure()
            plt.pcolormesh(t, f, 10*np.log10(Sxx))
            plt.title(f"Spectrogram: {file}")
            plt.ylabel('Frequency [Hz]')
            plt.xlabel('Time [sec]')
            plt.colorbar(label='dB')
            plt.show()

        except Exception as e:
            print(f"Error with {file}: {e}")

# ===== BAR GRAPH =====
plt.figure()
plt.bar(file_names, energies)
plt.title("Energy of Each Cough Sound")
plt.xticks(rotation=45)
plt.ylabel("Energy")
plt.show()

# ===== LINE GRAPH =====
plt.figure()
plt.plot(file_names, zcrs, marker='o')
plt.title("ZCR (Sound Sharpness)")
plt.xticks(rotation=45)
plt.ylabel("ZCR")
plt.show()

# ===== PIE CHART (ENERGY DISTRIBUTION) =====
total_energy = sum(energies)
sizes = [e / total_energy for e in energies]

plt.figure()
plt.pie(sizes, labels=file_names, autopct='%1.1f%%')
plt.title("Cough Energy Distribution")
plt.show()
