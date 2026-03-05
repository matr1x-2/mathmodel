import pandas as pd

df = pd.read_csv('/mnt/d/desktop/MCM/MCM2026/code/1.csv', header=None)
df['time_ms'] = df[5]
df['level'] = df[7]
df['voltage_mv'] = df[11]

# Segment indices from previous analysis: 95380 to 113195
start_idx = 95380
end_idx = 113195

segment = df.iloc[start_idx:end_idx+1].copy()

# Normalize time to start at 0 (seconds)
start_time = segment['time_ms'].iloc[0]
segment['time_sec'] = (segment['time_ms'] - start_time) / 1000.0

# Select columns
out = segment[['time_sec', 'level', 'voltage_mv']]
out.to_csv('/mnt/d/desktop/MCM/MCM2026/code/real_data.csv', index=False)
print("Extracted real_data.csv")
