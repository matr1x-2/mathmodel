import pandas as pd
import numpy as np

# Load csv without header
df = pd.read_csv('/mnt/d/desktop/MCM/MCM2026/code/1.csv', header=None)

# Infer columns based on observation
# 5: Timestamp (ms)
# 7: Level (int)
# 6: Status (boolean/string) - possibly is_charging
# 11: Voltage (mV)

df['time_ms'] = df[5]
df['level'] = df[7]
df['status'] = df[6]
df['voltage'] = df[11]

# Sort by time just in case
df = df.sort_values('time_ms')

# Convert time to seconds relative to start
# But we have many segments.

# Calculate time diff
df['dt'] = df['time_ms'].diff()

# Find segments of continuous data (e.g. gap < 1 hour?)
# And strictly discharging.
# Discharging usually means level is non-increasing.
# Also use the status column if possible.

print("Status values:", df['status'].unique())

# Filter for likely discharging status
# If column 6 is 'true'/'false', let's see correlation with level change.
# Calculate derivative of level
df['d_level'] = df['level'].diff()

# Look at segments where d_level <= 0 for a long time.

current_segment = []
segments = []

last_time = df.iloc[0]['time_ms']
segment_start_idx = 0

for i in range(1, len(df)):
    row = df.iloc[i]
    prev_row = df.iloc[i-1]
    
    time_diff = (row['time_ms'] - prev_row['time_ms']) / 1000.0 # seconds
    level_diff = row['level'] - prev_row['level']
    
    # Check continuity (e.g. gap < 5 minutes)
    is_continuous = time_diff < 300 
    
    # Check discharging (level shouldn't go up)
    # Allow small fluctuations or same level?
    # Ideally level should be non-increasing. If it increases, it's charging.
    is_discharging = level_diff <= 0
    
    if is_continuous and is_discharging:
        # Continue segment
        pass
    else:
        # End segment
        if i - 1 > segment_start_idx:
            segments.append((segment_start_idx, i-1))
        segment_start_idx = i

# Add last segment
if len(df) - 1 > segment_start_idx:
    segments.append((segment_start_idx, len(df)-1))

# Analyze segments to find the "best" one
# Criteria: 
# 1. Duration (long enough)
# 2. Level drop (significant drop)

best_segments = []
for start, end in segments:
    sub = df.iloc[start:end+1]
    duration_hrs = (sub['time_ms'].max() - sub['time_ms'].min()) / 1000.0 / 3600.0
    start_level = sub['level'].iloc[0]
    end_level = sub['level'].iloc[-1]
    level_drop = start_level - end_level
    
    slope = level_drop / duration_hrs if duration_hrs > 0 else 0
    
    # Filter for significant segments
    if duration_hrs > 1 and level_drop > 20: # Relaxed drop, just want significant
        best_segments.append({
            'start_idx': start,
            'end_idx': end,
            'duration_hrs': duration_hrs,
            'start_level': start_level,
            'end_level': end_level,
            'drop': level_drop,
            'slope_per_hour': slope
        })

# Sort by start_level (high to low)
best_segments.sort(key=lambda x: x['start_level'], reverse=True)

print(f"Found {len(best_segments)} candidate discharging segments.")
print("Top 5 starting with high SoC:")
for seg in best_segments[:5]:
    print(seg)
