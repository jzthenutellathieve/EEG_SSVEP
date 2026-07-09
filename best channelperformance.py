import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import tkinter as tk
from tkinter import filedialog
import os

# ==========================================
# 1. VISUAL STYLE CONFIGURATION (The "Right Graph" Look)
# ==========================================
# Reset to defaults to get the sans-serif look (DejaVu Sans/Arial)
plt.style.use('default') 

# specific adjustments to match the target image
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.grid'] = True       # Turn grid on by default
plt.rcParams['grid.alpha'] = 0.3       # Light grid
plt.rcParams['grid.color'] = '#cccccc' # Light grey grid
plt.rcParams['axes.linewidth'] = 0.8   # Standard box border
plt.rcParams['xtick.direction'] = 'out'
plt.rcParams['ytick.direction'] = 'out'

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Filters data to keep only 3-40 Hz."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

def get_sampling_rate(df):
    """Calculates FS automatically."""
    time_col = None
    for col in df.columns:
        if 'time' in col.lower():
            time_col = col
            break
    
    if time_col:
        try:
            clean_time = df[time_col].astype(str).str.strip()
            times = pd.to_datetime(clean_time, format='%y-%m-%d %H:%M:%S.%f')
            duration = (times.iloc[-1] - times.iloc[0]).total_seconds()
            if duration > 0: return len(df) / duration
        except Exception:
            pass
    return 187.0 # Default fallback

def get_freq_from_name(filename):
    """Extracts frequency from filename."""
    parts = filename.lower().split('_')
    for p in parts:
        if 'hz' in p:
            try:
                return int(p.replace('hz', '').replace('.csv', ''))
            except:
                pass
    return None

# ==========================================
# 3. MAIN SCRIPT
# ==========================================
print("--- STYLE REPLICATOR GRAPH GENERATOR ---")
print("1. Select ALL CSV files for ONE frequency.")

root = tk.Tk()
root.withdraw()
file_paths = filedialog.askopenfilenames(
    title='Select CSV files',
    filetypes=[('CSV Files', '*.csv')]
)

if not file_paths:
    print("No files selected.")
    exit()

# --- Initial Scan ---
first_df = pd.read_csv(file_paths[0])
first_df.columns = first_df.columns.str.strip()
FS = get_sampling_rate(first_df)
STIM_FREQ = get_freq_from_name(os.path.basename(file_paths[0]))

if not STIM_FREQ:
    STIM_FREQ = float(input("Could not detect frequency. Enter it manually: "))

print(f"Target Freq: {STIM_FREQ} Hz | Sampling Rate: {FS:.1f} Hz")

# --- Load Data ---
channel_data = {}
valid_cols = [c for c in first_df.columns if c.startswith('CH')]

for fp in file_paths:
    try:
        df = pd.read_csv(fp)
        df.columns = df.columns.str.strip()
        for col in valid_cols:
            if col in df.columns:
                raw = df[col].values
                clean = butter_bandpass_filter(raw, 3, 40, FS)
                samps = int(4.0 * FS)
                if len(clean) > samps:
                    if col not in channel_data: channel_data[col] = []
                    channel_data[col].append(clean[:samps])
    except Exception:
        pass

# ==========================================
# 4. PLOTTING (Modified Visuals)
# ==========================================
fig, ax = plt.subplots(figsize=(10, 6))

# Prepare to find the best channel for the title
max_peak_val = 0
best_ch_name = ""

# Standard Matplotlib color cycle (Blue, Orange, Green, Red, Purple, Brown, Pink, Grey...)
# This matches the "Right" graph exactly.
prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']

# Plot each channel
for i, (ch_name, trials) in enumerate(channel_data.items()):
    avg_sig = np.mean(np.array(trials), axis=0)
    
    n = len(avg_sig)
    freqs = np.fft.rfftfreq(n, d=1/FS)
    fft_vals = np.abs(np.fft.rfft(avg_sig)) * 2 / n 
    
    # Track best channel
    idx_target = np.where((freqs >= STIM_FREQ-1) & (freqs <= STIM_FREQ+1))[0]
    if len(idx_target) > 0:
        peak = np.max(fft_vals[idx_target])
        if peak > max_peak_val:
            max_peak_val = peak
            best_ch_name = ch_name
    
    # Pick color cyclically
    color = colors[i % len(colors)]
    
    # Plot Line: Slightly thinner, standard alpha
    ax.plot(freqs, fft_vals, label=ch_name, color=color, linewidth=1.5, alpha=0.9)

# --- APPLYING THE "RIGHT GRAPH" STYLE ---

# 1. Single Target Line (Dark Grey dashed line)
ax.axvline(x=STIM_FREQ, color='#555555', linestyle='--', linewidth=1.5, label=f'{STIM_FREQ}Hz Target')

# 2. Axis Settings
ax.set_xlim(0, 30) # The right graph cuts off exactly at 30
ax.set_ylim(0, max_peak_val * 1.15) 

# 3. Typography (Standard Sans-Serif, Regular Weight)
ax.set_xlabel("Frequency (Hz)", fontsize=11)
ax.set_ylabel("Amplitude", fontsize=11)
ax.set_title(f"Average FFT for {STIM_FREQ}Hz Stimulus (Best: {best_ch_name})", 
             fontsize=13, pad=10) # Centered title

# 4. Legend (Top Left, White Background)
# The right graph has the legend in the upper left with a visible frame
ax.legend(loc='upper left', 
          frameon=True, 
          fancybox=True, 
          framealpha=0.9, 
          edgecolor='#cccccc',
          fontsize=9)

# 5. Grid is already handled by plt.rcParams above, but ensuring it's behind the data
ax.set_axisbelow(True)

# Save
filename = f"StyleReplicated_{STIM_FREQ}Hz.png"
plt.savefig(filename, dpi=300, bbox_inches='tight')
print(f"\nAnalysis Complete!")
print(f"Best Channel: {best_ch_name}")
print(f"Graph saved as: {filename}")
plt.show()