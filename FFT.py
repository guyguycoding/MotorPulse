import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FILE_PATH = "data/W0/W0_run03_24V.csv"

SAMPLING_RATE = 100  # Hz

df = pd.read_csv(FILE_PATH)

ax = df["X (m/s^2)"].values
ay = df["Y (m/s^2)"].values
az = df["Z (m/s^2)"].values

magnitude = np.sqrt(ax**2 + ay**2 + az**2)

# Remove DC offset
magnitude = magnitude - np.mean(magnitude)

# FFT
fft_vals = np.fft.rfft(magnitude)
fft_freq = np.fft.rfftfreq(len(magnitude), d=1/SAMPLING_RATE)

fft_magnitude = np.abs(fft_vals)

plt.figure(figsize=(8,5))
plt.plot(fft_freq, fft_magnitude)
plt.xlim(0, 50)  # show 0–50 Hz
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("FFT Spectrum - W0")
plt.grid(True)

plt.savefig("fft_W0F.png", dpi=300)
plt.show()