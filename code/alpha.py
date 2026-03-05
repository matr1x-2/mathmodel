import pandas as pd
import numpy as np
import math
from scipy.optimize import curve_fit
try:
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except ImportError:
    pass

CSV_PATH = '2018-08-28_oed_0_CH42.csv'
T0 = 298.15
R_GAS = 8.314
ACTIVATION_ENERGY_J = 45000

def get_exp_term(T_K):
    # exp( Ea/R * (1/T - 1/T0) )
    exponent = (ACTIVATION_ENERGY_J / R_GAS) * (1.0 / T_K - 1.0 / T0)
    return np.exp(exponent)

def model_func(X, A, alpha):
    # X is tuple (T_K_array, Cycle_array)
    T, N = X
    E = np.exp((ACTIVATION_ENERGY_J / R_GAS) * (1.0 / T - 1.0 / T0))
    # R = A * E * (1 + alpha * sqrt(N))
    return A * E * (1.0 + alpha * np.sqrt(N))

def find_rest_voltage_before(discharge_idx, group):
    idx_pos = group.index.get_loc(discharge_idx)
    before = group.iloc[:idx_pos]
    if before.empty:
        return None
    # prefer rows with abs(current) < 0.05
    near_zero = before[np.abs(before['Current']) < 0.05]
    if not near_zero.empty:
        return near_zero['Voltage'].iloc[-1]
    # fallback
    i = (np.abs(before['Current'])).idxmin()
    return before.loc[i, 'Voltage']

def analyze(csv_path=CSV_PATH):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['Cycle_Index', 'Current', 'Voltage', 'Temperature'])
    df['Cycle_Index'] = df['Cycle_Index'].astype(int)
    df = df.sort_values(['Cycle_Index', 'Test_Time'])
    df['Temperature_K'] = df['Temperature'] + 273.15

    # 1. Extract R_actual for each cycle
    cycles = []
    temps = []
    r_actuals = []

    unique_cycles = sorted(df['Cycle_Index'].unique())
    print(f"Processing {len(unique_cycles)} cycles...")

    for cycle in unique_cycles:
        if cycle == 0: continue
        
        g = df[df['Cycle_Index'] == cycle]
        
        # Identify discharge start
        dis = g[g['Current'] < -0.1]
        if dis.empty: continue
        
        discharge_idx = dis.index[0]
        V_dis = g.loc[discharge_idx, 'Voltage']
        I_dis = abs(g.loc[discharge_idx, 'Current'])
        V_rest = find_rest_voltage_before(discharge_idx, g)
        
        if V_rest is None or I_dis == 0: continue
        
        R_act = (V_rest - V_dis) / I_dis
        T_avg = g['Temperature_K'].mean()
        
        # Filter outliers if necessary (e.g. extremely huge resistance)
        if R_act > 1.0 or R_act < 0.0:
            continue

        cycles.append(cycle)
        temps.append(T_avg)
        r_actuals.append(R_act)

    if not cycles:
        print("No valid data points found.")
        return

    cycles_arr = np.array(cycles)
    temps_arr = np.array(temps)
    r_act_arr = np.array(r_actuals)

    print(f"Collected {len(cycles_arr)} data points.")

    # 2. Fit parameters A and alpha
    # Initial guess: A approx 0.02 (from previous observation), alpha small positive
    p0 = [0.02, 0.001]
    
    try:
        popt, pcov = curve_fit(model_func, (temps_arr, cycles_arr), r_act_arr, p0=p0)
        A_fit, alpha_fit = popt
        perr = np.sqrt(np.diag(pcov))
        
        print("\n" + "="*40)
        print("OPTIMIZATION RESULTS")
        print("="*40)
        print(f"Fitted Pre-factor A (R0_base) = {A_fit}")
        print(f"Fitted alpha                  = {alpha_fit}")
        print(f"Std Error (A)                 = {perr[0]}")
        print(f"Std Error (alpha)             = {perr[1]}")
        print("="*40 + "\n")
        
    except Exception as e:
        print(f"Optimization failed: {e}")
        return

    # 3. Calculate metrics and save
    r_pred = model_func((temps_arr, cycles_arr), *popt)
    residuals = r_act_arr - r_pred
    rmse = np.sqrt(np.mean(residuals**2))
    print(f"RMSE: {rmse}")

    results_df = pd.DataFrame({
        'Cycle': cycles_arr,
        'Temperature_K': temps_arr,
        'R_Actual': r_act_arr,
        'R_Predicted': r_pred,
        'Residual': residuals
    })
    results_df.to_csv('alpha_optimization_results.csv', index=False)
    print("Saved alpha_optimization_results.csv")

    # 4. Plot
    if '_HAS_PLT' in globals() and _HAS_PLT:
        try:
            plt.figure(figsize=(10, 6))
            
            # Scatter plot of actual data
            # To visualize in 2D, we can plot R vs Cycle. 
            # Since T varies, points might scatter. We can adjust R to a reference T0 to disable T effect for plotting.
            # R_norm = R_actual / E(T) approx A * (1 + alpha * sqrt(N))
            
            E_terms = get_exp_term(temps_arr)
            R_norm_act = r_act_arr / E_terms
            R_norm_pred = r_pred / E_terms
            
            plt.scatter(cycles_arr, R_norm_act, alpha=0.5, label='Actual (Normalized to 298K)')
            
            # Plot the theoretical curve for the fitted parameters at T0
            # Curve: y = A * (1 + alpha * sqrt(N))
            
            N_grid = np.linspace(cycles_arr.min(), cycles_arr.max(), 100)
            R_curve = A_fit * (1.0 + alpha_fit * np.sqrt(N_grid))
            
            plt.plot(N_grid, R_curve, 'r-', linewidth=2, label=f'Fit: A={A_fit:.4f}, alpha={alpha_fit:.2e}')
            
            plt.xlabel('Cycle Number (N)')
            plt.ylabel('Resistance Normalized to 298.15K (Ohm)')
            plt.title('R vs Cycle (Temperature Corrected)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('alpha_fit_optimized.png', dpi=150)
            print("Saved alpha_fit_optimized.png")
            
        except Exception as e:
            print(f"Plotting failed: {e}")

if __name__ == '__main__':
    analyze()
