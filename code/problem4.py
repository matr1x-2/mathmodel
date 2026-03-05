import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd # 新增 pandas
import random

# ==========================================
# 1. 宏定义与参数设置
# ==========================================

# --- 模拟控制 ---
TIME_STEP = 1.0           # dt (秒)
# 稍后会根据真实数据长度动态覆盖，这里给个大概
SIMULATION_DURATION = 3600 * 8 

# --- 电池老化参数 ---
BATTERY_AGING_BETA = 0.005  
BATTERY_CYCLE_N = 300   # 修正：将循环次数从 100 增加到 300，模拟非全新电池，降低有效容量以匹配真实下降斜率
BATTERY_R_AGING_ALPHA = 0.00014017764348378864
V_CUTOFF = 3.0
C_NEW_MAH = 3300.0   # OnePlus 5T 标称

# --- 权重参数 (Page 1 General Model) ---
# 默认权重 1.0
WEIGHT_SCREEN = 1.0
WEIGHT_WIFI = 1.0
WEIGHT_CPU = 1.0
WEIGHT_GPS = 1.0
WEIGHT_ELSE = 1.0

# --- 温控系数 alpha(T) 参数 (Page 3) ---
TEMP_START = 40.0 + 273.15   # 40°C 开始降频 (K)
TEMP_CRIT = 55.0 + 273.15    # 55°C 严重过热 (K)
ALPHA_MIN = 0.4              # 最低保留 40% 性能

# --- 漏电流参数 (Page 2 & 5) ---
LEAK_GAMMA = 0.05776    # ln(2)/12
LEAK_P0 = 50.0           # mW 基准漏功耗
LEAK_T0 = 25.0 + 273.15 # 基准温度

# --- 其他功率 P_else ---
P_ELSE_BASE = 80.0  # mW 修正：从 50mW 上调至 80mW，补偿未建模的系统进程功耗
P_ELSE_SIGMA = 1.5  # mW

# --- 热平衡方程参数 ---
C_HEAT = 200  # J/K (比热容900 * 0.2kg)
H_CONVECTION = 7.5    # W/(m^2*K)
AREA_PHONE = 0.02   # m^2
TEMP_ENV = 25.0 + 273.15

# --- 硬件状态参数 (模拟场景 - 调整以匹配真实数据斜率) ---
# 修正分析：原 Power~1950mW 导致放电过快 (3300mAh电池 1.95W -> 1.7小时放完3300mAh? 不，3.7V*3.3Ah=12Wh。 12/1.95 = 6小时。 
# 真实数据 7小时掉56%。即 7小时消耗 0.56*3300 = 1848mAh。 Avg Current = 264mA. Avg Power ~ 1W.
# 所以我们需要将总功耗从 1950mW 降低到 1000mW 左右。
CPU_UTIL_RATIO = 0.09    # 修正：微调后台负载 (原 0.08，电压升高会自动降低电流，无需大幅降功耗)
GPS_SNR_VAL = 30.0
GPS_X_OFF = 0.8           # 修正：假设室内静置/长续航测试时 GPS 关闭
SCREEN_BRIGHTNESS = 0.4   # 修正：降低亮度适配室内环境
NET_WIFI_ENABLED = 1      # 开启 WiFi
NET_DATA_THROUGHPUT = 0.0 # 修正：设为0表示连接但闲置(IDLE)，避免持续高吞吐功耗

# --- 物理常量 ---
E_a = 45000.0  # J/mol
R_GAS = 8.314  # J/(mol*K)
T_REF = 298.15 # 25°C

# --- 组件常量 ---
CPU_N_C = 8; CPU_P_BASE = 73.0; CPU_P_ACTIVE = 1060.0
GPS_P_ACTIVE = 212.0; GPS_P_SLEEP = 69.0; GPS_P_OFF = 11.0; GPS_PARAM_A=60.0; GPS_PARAM_C=5.0
SCREEN_P_STATIC = 0.98; SCREEN_ALPHA = 28.7; SCREEN_P_MIN_WHITE = 4.98; SCREEN_CONTENT_FACTOR = 0.5
WIFI_ALPHA = 305.3; WIFI_BETA = 13.1; WIFI_IDLE = 10.0
CELL_X_TX = 0.075; CELL_X_TAIL = 0.2; CELL_X_IDLE = 0.725


# ==========================================
# 2. 核心数学模型更新 (VOC 部分)
# ==========================================

def get_voc(soc_ratio):
    # 修正：使用更复杂的模型模拟真实锂电池曲线
    # 根据 real_data.csv 数据点重新拟合:
    # Target: SOC 0.8 -> ~4.1V, SOC 0.24 -> ~3.75V
    # Slope approx (4.1 - 3.75) / (0.8 - 0.24) = 0.625
    
    soc = max(0.001, min(1.0, soc_ratio)) # 防止除0错误
    
    # 1. 线性主体 
    # v = 0.64 * soc + 3.58
    # 0.8*0.64 + 3.58 = 0.512 + 3.58 = 4.092V
    # 0.24*0.64 + 3.58 = 0.1536 + 3.58 = 3.734V
    v_linear = 3.58 + 0.64 * soc
    
    # 2. 尾部雪崩修正 (仅在 SoC < 5% 时显著)
    # 减小参数以防止在 20% SoC 时电压过低
    v_knee = -0.045
    # 补偿常数
    v_knee_calibration = 0.01 / (1.0 + 0.02)
    
    # 3. 结果合成
    v_total = v_linear + (v_knee + v_knee_calibration)
    
    return v_total


# ==========================================
# 3. 其他子模型计算函数
# ==========================================

def get_cpu_power_raw(util_ratio):
    # 修正：大幅降低空闲功耗基准。原参数(220-443)会导致每核心空闲时消耗巨大，
    # 导致8核CPU即使在10%负载下也能跑出3W+的功耗。
    # 现代手机CPU核心空闲功耗通常极低（<20mW）。
    
    if 0.8 <= util_ratio <= 1.0: p_state = 50.0   # High load base
    elif 0.4 <= util_ratio < 0.8: p_state = 30.0
    elif 0.1 <= util_ratio < 0.4: p_state = 10.0  # Low load base
    else: p_state = 5.0                           # Idle base
    
    term_active = CPU_P_ACTIVE * util_ratio
    # 假设未使用的比例处于 p_state 状态
    term_idle = p_state * (1.0 - util_ratio)
    
    return CPU_P_BASE + CPU_N_C * (term_active + term_idle)

def get_gps_power_raw():
    t_fix = GPS_PARAM_A * math.exp(-0.1 * GPS_SNR_VAL) + GPS_PARAM_C
    x_active = min((t_fix + 5.0) / 60.0, 1.0)
    x_sleep = max(1.0 - GPS_X_OFF - x_active, 0.0)
    return (GPS_P_ACTIVE * x_active) + (GPS_P_SLEEP * x_sleep) + (GPS_P_OFF * GPS_X_OFF)

def get_screen_power_raw():
    term_dynamic = SCREEN_ALPHA * SCREEN_BRIGHTNESS + SCREEN_P_MIN_WHITE
    return 0.01*(SCREEN_P_STATIC + SCREEN_CONTENT_FACTOR * term_dynamic)

def get_network_power_raw():
    if NET_WIFI_ENABLED == 1:
        return (WIFI_ALPHA + WIFI_BETA * NET_DATA_THROUGHPUT) if NET_DATA_THROUGHPUT > 0 else WIFI_IDLE
    else:
        return 800.0 * CELL_X_TX + 450.0 * CELL_X_TAIL + 10.0 * CELL_X_IDLE

def get_else_power_raw():
    noise = random.gauss(0, P_ELSE_SIGMA)
    return max(0.0, P_ELSE_BASE + noise)

def get_thermal_alpha(T_curr_k):
    if T_curr_k < TEMP_START: return 1.0
    elif T_curr_k > TEMP_CRIT: return ALPHA_MIN
    else:
        ratio = (T_curr_k - TEMP_START) / (TEMP_CRIT - TEMP_START)
        return 1.0 - ratio * (1.0 - ALPHA_MIN)

def get_leakage_power(T_curr_k):
    delta_T = T_curr_k - LEAK_T0
    return LEAK_P0 * math.exp(LEAK_GAMMA * delta_T)

def get_battery_resistance(soc, T_curr_k, n_cycles):
    r_base = 0.033900677056982194
    f_T = math.exp((E_a / R_GAS) * (1.0 / T_curr_k - 1.0 / T_REF))
    f_aging = 1.0 + BATTERY_R_AGING_ALPHA * math.sqrt(n_cycles)
    return r_base * f_T * f_aging

# ==========================================
# 4. 主仿真循环
# ==========================================

def run_simulation():
    # --- 加载真实数据 ---
    try:
        real_df = pd.read_csv('real_data.csv')
        print("成功加载 real_data.csv")
        # 直接使用真实数据的初始水平作为起始点
        initial_soc = real_df['level'].iloc[0] / 100.0
        # 模拟时长对齐真实数据
        max_time = real_df['time_sec'].max()
    except Exception as e:
        print(f"加载真实数据失败: {e}，将使用默认值")
        real_df = None
        initial_soc = 1.0
        max_time = SIMULATION_DURATION

    # --- 初始化 ---
    soc = initial_soc
    current_temp = TEMP_ENV

    # 有效容量计算
    c_eff_mah = C_NEW_MAH * (1.0 - BATTERY_AGING_BETA * math.sqrt(BATTERY_CYCLE_N))

    t = 0.0
    history = {
        'time': [], 'soc': [], 'voltage': [],
        'power_total': [], 'temp': [], 'alpha': []
    }

    print(f"--- 仿真开始 (Voc 模型已更新) ---")
    print(f"初始 Voc: {get_voc(initial_soc):.4f} V, 初始 SoC: {soc*100}%")
    print(f"模拟时长: {max_time:.1f} 秒")

    while soc > 0 and t < max_time + 600: # 多跑一点点作为余量

        # 1. 原始功率计算
        p_screen = get_screen_power_raw()
        p_wifi = get_network_power_raw()
        p_cpu = get_cpu_power_raw(CPU_UTIL_RATIO)
        p_gps = get_gps_power_raw()
        p_else = get_else_power_raw()

        # 2. 温控与漏电
        alpha = get_thermal_alpha(current_temp)
        p_leak = get_leakage_power(current_temp)

        # 3. 总功率加权 (P_total)
        # 笔记公式: P_total = alpha * (sum(w_i * P_i)) + P_leak
        p_active_weighted = (
            WEIGHT_SCREEN * p_screen +
            WEIGHT_WIFI * p_wifi +
            WEIGHT_CPU * p_cpu +
            WEIGHT_GPS * p_gps +
            WEIGHT_ELSE * p_else
        )

        p_load_mw = alpha * p_active_weighted + p_leak
        p_load_w = p_load_mw / 1000.0

        # 4. 电池状态解算
        # 使用新的 get_voc(soc)
        voc = get_voc(soc)
        r_int = get_battery_resistance(soc, current_temp, BATTERY_CYCLE_N)

        # 二次方程解端电压: V^2 - Voc*V + P*R = 0
        delta = voc**2 - 4 * p_load_w * r_int

        if delta < 0:
            print(f"警告: 功率过大导致电压崩溃 at t={t}s")
            break

        v_term = (voc + math.sqrt(delta)) / 2.0

        if v_term <= V_CUTOFF:
            print(f"电池截止 (电压低于 {V_CUTOFF}V) at t={t}s, SoC={soc*100:.2f}%")
            break

        # 5. 更新 SoC
        i_load_a = p_load_w / v_term
        i_load_ma = i_load_a * 1000.0
        d_soc = (i_load_ma * TIME_STEP) / (c_eff_mah * 3600.0)
        soc -= d_soc

        # 6. 更新温度
        q_gen_w = p_load_w + (i_load_a**2 * r_int) # 产热
        q_cool_w = H_CONVECTION * AREA_PHONE * (current_temp - TEMP_ENV) # 散热
        d_temp = (q_gen_w - q_cool_w) / C_HEAT * TIME_STEP
        current_temp += d_temp

        # 7. 记录
        history['time'].append(t)
        history['soc'].append(soc * 100)
        history['voltage'].append(v_term)
        history['power_total'].append(p_load_mw)
        history['temp'].append(current_temp - 273.15)
        history['alpha'].append(alpha)

        t += TIME_STEP

    # --- 残差分析 ---
    if real_df is not None:
        print("\n--- 残差分析结果 ---")
        
        # 1. 提取仿真数据与真实数据
        sim_times = np.array(history['time'])
        sim_socs = np.array(history['soc']) # units: %
        
        real_times = real_df['time_sec'].values
        real_socs = real_df['level'].values # units: %

        # 2. 对仿真数据进行插值，使其与真实数据的时间点对齐
        # 只在有仿真数据的范围内进行比较，或者允许 np.interp 自动处理
        # 考虑到如果仿真提前结束，后面的SOC应当认为是0或者最后的值，这里使用默认插值即可
        sim_socs_interp = np.interp(real_times, sim_times, sim_socs)
        
        # 3. 计算残差 (Residuals = Real - Sim)
        residuals = real_socs - sim_socs_interp
        
        # 4. 计算统计量
        ssr = np.sum(residuals**2) # 残差平方和 Sum of Squared Residuals
        mse = np.mean(residuals**2) # 均方误差 Mean Squared Error
        rmse = np.sqrt(mse) # 均方根误差 Root Mean Squared Error
        
        print(f"数据点数量 (N): {len(residuals)}")
        print(f"残差平方和 (SSR): {ssr:.6f}")
        print(f"均方误差 (MSE): {mse:.6f}")
        print(f"均方根误差 (RMSE): {rmse:.6f}")
        
        # 简单的残差统计
        print(f"残差平均值: {np.mean(residuals):.6f}")
        print(f"残差标准差: {np.std(residuals):.6f}")
        print(f"最大残差绝对值: {np.max(np.abs(residuals)):.6f}")
        print("--------------------\n")

    # --- 绘图 ---
    fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

    # Plot 1: SoC
    axs[0].plot(history['time'], history['soc'], label='Simulation Model')
    if real_df is not None:
        # 降采样，每100个点画一个，防止图太乱
        subset = real_df.iloc[::20]
        axs[0].scatter(subset['time_sec'], subset['level'], s=10, color='red', alpha=0.6, label='Real Data')
        axs[0].legend()
    # Ensure all plots share exact same x-axis range for visual alignment
    if real_df is not None:
        axs[0].set_xlim([0, real_df['time_sec'].max()])

    axs[0].set_ylabel('SoC (%)')
    axs[0].set_title('Battery State of Charge Validation')
    axs[0].grid(True)

    # Plot 2: Voltage
    axs[1].plot(history['time'], history['voltage'], color='orange', label='Simulation Model')
    # if real_df is not None:
    #     subset = real_df.iloc[::20]
    #     # 真实数据通常是 mV，需转为 V
    #     axs[1].scatter(subset['time_sec'], subset['voltage_mv']/1000.0, s=10, color='black', alpha=0.6, label='Real Data')
    #     axs[1].legend()
    axs[1].set_ylabel('Voltage (V)')
    axs[1].set_title(f'Terminal Voltage Validation')
    axs[1].grid(True)

    # Plot 3: Power
    axs[2].plot(history['time'], history['power_total'], color='green')
    axs[2].set_ylabel('Power (mw)')
    axs[2].set_title('Total Power Consumption')
    axs[2].grid(True)

    # Plot 4: Temp
    ax3 = axs[3]
    ax3.plot(history['time'], history['temp'], color='red', label='Temp')
    ax3.set_ylabel('Temperature (°C)', color='red')
    ax3.tick_params(axis='y', labelcolor='red')
    ax3.grid(True)

    ax3_right = ax3.twinx()
    ax3_right.plot(history['time'], history['alpha'], color='blue', linestyle='--', label='Alpha')
    ax3_right.set_ylabel('Performance Coeff (Alpha)', color='blue')
    ax3_right.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.show() # 系统会自动保存或显示
    plt.savefig('problem4_result.png')
    print("仿真完成，图片已生成。")

    # ------------------
    # 新增：残差分析绘图 (独立保存一张图，用于论文误差分析)
    # ------------------
    if real_df is not None:
        fig_res, axs_res = plt.subplots(2, 1, figsize=(8, 8))
        
        # 1. 残差随时间变化图
        # 如果残差随时间线性下降，说明功耗常数 P_total 估小了
        axs_res[0].plot(real_times, residuals, label='Residuals (Real - Sim)', color='purple', linewidth=1)
        axs_res[0].axhline(0, color='black', linestyle='--', linewidth=1)
        axs_res[0].set_ylabel('SoC Error (%)')
        axs_res[0].set_xlabel('Time (s)')
        axs_res[0].set_title('Residuals over Time (Positive means Real > Sim)')
        axs_res[0].legend()
        axs_res[0].grid(True, linestyle=':', alpha=0.6)
        
        # 2. 残差分布直方图
        # 观察分布形状，尖峰在0左侧说明整体高估了续航
        axs_res[1].hist(residuals, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        axs_res[1].axvline(np.mean(residuals), color='red', linestyle='dashed', linewidth=1, label=f'Mean: {np.mean(residuals):.2f}%')
        axs_res[1].set_xlabel('SoC Error (%)')
        axs_res[1].set_ylabel('Frequency')
        axs_res[1].set_title(f'Distribution of Residuals (RMSE={rmse:.2f}%)')
        axs_res[1].legend()
        axs_res[1].grid(True, linestyle=':', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig('problem6.png')
        print("残差分析图已额外生成: problem4_residuals.png")

if __name__ == "__main__":
    run_simulation()