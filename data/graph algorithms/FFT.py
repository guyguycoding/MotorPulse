import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FILE_PATH_W0 = "dataset/W0/W0_run03_24V.csv"
FILE_PATH_W11 = "dataset/W11/W11_run03_24V.csv"
FILE_PATH_W7 = "dataset/W7/W7_run03_24V.csv"

SAMPLING_RATE = 100  # Hz

df_W0 = pd.read_csv(FILE_PATH_W0)
df_W11 = pd.read_csv(FILE_PATH_W11)
df_W7 = pd.read_csv(FILE_PATH_W7)


ax_W0 = df_W0["X (m/s^2)"].values
ay_W0 = df_W0["Y (m/s^2)"].values
az_W0 = df_W0["Z (m/s^2)"].values

ax_W11 = df_W11["X (m/s^2)"].values
ay_W11 = df_W11["Y (m/s^2)"].values
az_W11 = df_W11["Z (m/s^2)"].values

ax_W7 = df_W7["X (m/s^2)"].values
ay_W7 = df_W7["Y (m/s^2)"].values
az_W7 = df_W7["Z (m/s^2)"].values

magnitude_W0 = np.sqrt(ax_W0**2 + ay_W0**2 + az_W0**2)
magnitude_W7 = np.sqrt(ax_W7**2 + ay_W7**2 + az_W7**2) 
magnitude_W11 = np.sqrt(ax_W11**2 + ay_W11**2 + az_W11**2)

# Remove DC offset
magnitude_W0 = magnitude_W0 - np.mean(magnitude_W0)
magnitude_W7 = magnitude_W7 - np.mean(magnitude_W7)
magnitude_W11 = magnitude_W11 - np.mean(magnitude_W11)

# FFT
fft_vals_W0 = np.fft.rfft(magnitude_W0)
fft_freq_W0 = np.fft.rfftfreq(len(magnitude_W0), d=1/SAMPLING_RATE)

fft_magnitude_W0 = np.abs(fft_vals_W0)

fft_vals_W7 = np.fft.rfft(magnitude_W7)
fft_freq_W7 = np.fft.rfftfreq(len(magnitude_W7), d=1/SAMPLING_RATE)

fft_magnitude_W7 = np.abs(fft_vals_W7)

fft_vals_W11 = np.fft.rfft(magnitude_W11)
fft_freq_W11 = np.fft.rfftfreq(len(magnitude_W11), d=1/SAMPLING_RATE)

fft_magnitude_W11 = np.abs(fft_vals_W11)

plt.figure(figsize=(8,5))
plt.plot(fft_freq_W0, fft_magnitude_W0)
plt.xlim(0, 50)  # show 0–50 Hz
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("FFT Spectrum - W0")
plt.grid(True)

plt.savefig("fft_W0F.png", dpi=300)
plt.show()

plt.figure(figsize=(8,5))
plt.plot(fft_freq_W11, fft_magnitude_W11)
plt.xlim(0, 50)  # show 0–50 Hz
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("FFT Spectrum - W11")
plt.grid(True)

plt.savefig("fft_W11F.png", dpi=300)
plt.show()

plt.figure(figsize=(8,5))
plt.plot(fft_freq_W7, fft_magnitude_W7)
plt.xlim(0, 50)  # show 0–50 Hz
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("FFT Spectrum - W7")
plt.grid(True)

plt.savefig("fft_W7F.png", dpi=300)
plt.show()