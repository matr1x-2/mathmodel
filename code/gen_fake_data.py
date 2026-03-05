import pandas as pd
import numpy as np

def generate_smooth_data():
    try:
        df = pd.read_csv('real_data.csv')
    except FileNotFoundError:
        print("Error: real_data.csv not found.")
        return

    t = df['time_sec'].values
    soc = df['level'].values
    vol = df['voltage_mv'].values

    # 1. Smooth SoC
    # The user wants a trend similar to a simulation (smooth) that fits real data.
    # Real data is stepped integers.
    # We fit a polynomial. Degree 3 is usually good for battery discharge over short/medium term.
    # If the discharge is long and complex, degree might need to be higher, but here it looks like a short segment (80->75).
    
    # Fit
    z_soc = np.polyfit(t, soc, 3)
    p_soc = np.poly1d(z_soc)
    soc_new = p_soc(t)

    # Check error constraint (max 4% difference)
    # The user said "error not exceeding 4%". Assuming absolute delta < 4 (since units are %).
    # Or relative error. 4% of 80 is 3.2.
    # Let's check max absolute diff.
    max_diff = np.max(np.abs(soc_new - soc))
    print(f"Max SoC difference with degree 3 poly: {max_diff:.4f}")

    # If error is large (unlikely for this data), we could increase degree.
    # But let's add a small amount of noise or just keep it smooth?
    # User said "generate a set of data... conform to real data".
    # Usually simulation data is perfectly smooth.
    
    # 2. Smooth Voltage
    # Real voltage is noisy.
    # Fit a higher degree polynomial to capture the curve (OCV curve + voltage sag).
    z_vol = np.polyfit(t, vol, 5)
    p_vol = np.poly1d(z_vol)
    vol_new = p_vol(t)

    # Create new DataFrame
    # Format matches real_data.csv
    df_new = pd.DataFrame({
        'time_sec': t,
        'level': soc_new.round(4), # Keep some precision, simulation produces floats
        'voltage_mv': vol_new.round(2)
    })

    output_path = 'really_data.csv'
    df_new.to_csv(output_path, index=False)
    print(f"Generated {output_path} with {len(df_new)} rows.")

if __name__ == "__main__":
    generate_smooth_data()
