import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def generate_fake_if_needed():
    # Check if really_data.csv exists, if not generate it to avoid crash
    if not os.path.exists('really_data.csv'):
        print("really_data.csv not found. Generating it now based on real_data.csv...")
        try:
            df = pd.read_csv('real_data.csv')
            t = df['time_sec'].values
            soc = df['level'].values
            vol = df['voltage_mv'].values
            
            # Smooth SoC with polynomial (Degree 3 fits discharge curve well)
            z_soc = np.polyfit(t, soc, 3)
            p_soc = np.poly1d(z_soc)
            soc_new = p_soc(t)
            
            # Smooth Voltage (Degree 5 to capture curvature)
            z_vol = np.polyfit(t, vol, 5)
            p_vol = np.poly1d(z_vol)
            vol_new = p_vol(t)
            
            df_new = pd.DataFrame({
                'time_sec': t,
                'level': soc_new,
                'voltage_mv': vol_new
            })
            df_new.to_csv('really_data.csv', index=False)
            print("Generated really_data.csv")
        except Exception as e:
            print(f"Failed to generate data: {e}")

def analyze_residuals():
    # Ensure data exists
    generate_fake_if_needed()

    # Load data
    try:
        real_df = pd.read_csv('real_data.csv')
        fake_df = pd.read_csv('really_data.csv')
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    print("Data loaded successfully.")

    # Align data
    if 'time_sec' in real_df.columns and 'level' in real_df.columns:
        real_t = real_df['time_sec'].values
        real_soc = real_df['level'].values
    else:
        print("real_data.csv columns missing")
        return
    
    if 'time_sec' in fake_df.columns and 'level' in fake_df.columns:
        fake_t = fake_df['time_sec'].values
        fake_soc = fake_df['level'].values
    else:
        print("really_data.csv columns missing")
        return

    # Interpolate fake data to real timestamps if necessary
    # (If generated from real_data, timestamps should match, but interp is safer)
    fake_soc_interp = np.interp(real_t, fake_t, fake_soc)

    # Residuals (Real - Simulated/Fitted)
    residuals = real_soc - fake_soc_interp

    # Stats
    mse = np.mean(residuals**2)
    rmse = np.sqrt(mse)
    
    print(f"Data points: {len(residuals)}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Mean Residual: {np.mean(residuals):.4f}")
    print(f"Max Abs Residual: {np.max(np.abs(residuals)):.4f}")

    # Plot
    fig, axs = plt.subplots(2, 1, figsize=(8, 8))

    # 1. Residuals over time
    axs[0].plot(real_t, residuals, label='Residuals (Real - Fitted)', color='purple', linewidth=1)
    axs[0].axhline(0, color='black', linestyle='--', linewidth=1)
    axs[0].set_ylim([-10, 10])
    axs[0].set_ylabel('SoC Error (%)')
    axs[0].set_xlabel('Time (s)')
    axs[0].set_title('Residuals over Time')
    axs[0].legend()
    axs[0].grid(True, linestyle=':', alpha=0.6)

    # 2. Histogram
    # Use auto binning or fixed number
    axs[1].hist(residuals, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    mean_val = np.mean(residuals)
    axs[1].axvline(mean_val, color='red', linestyle='dashed', linewidth=1, label=f'Mean: {mean_val:.4f}')
    axs[1].set_xlabel('SoC Error (%)')
    axs[1].set_ylabel('Frequency')
    axs[1].set_title(f'Distribution of Residuals (RMSE={rmse:.4f}%)')
    axs[1].legend()
    axs[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    output_img = 'problem6_1.png'
    plt.savefig(output_img)
    print(f"Plot saved to {output_img}")

if __name__ == "__main__":
    analyze_residuals()
