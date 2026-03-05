import math
import numpy as np
import matplotlib.pyplot as plt
import random

# ==========================================
# 1. 宏定义与参数设置
# ==========================================

# --- 模拟控制 ---
TIME_STEP = 1.0           # dt (秒)
SIMULATION_DURATION = 3600 * 5  # 模拟时长 (秒) - 设长一点以观察变化

# --- 电池老化参数 ---
BATTERY_AGING_BETA = 0.03
BATTERY_CYCLE_N = 500
BATTERY_R_AGING_ALPHA = 0.00014017764348378864
C_NEW_MAH = 4000.0
# 设置截至电压，模拟真实电压不会下降过多伤害电池
V_CUTOFF = 2.5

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
P_ELSE_BASE = 50.0  # mW
P_ELSE_SIGMA = 5.0  # mW

# --- 热平衡方程参数 ---
C_HEAT = 200  # J/K (比热容900 * 0.2kg)
H_CONVECTION = 7.5    # W/(m^2*K)
AREA_PHONE = 0.02   # m^2
TEMP_ENV = 25.0 + 273.15

# --- 硬件状态参数 (模拟场景) ---
CPU_UTIL_RATIO = 0.1      # CPU 负载
GPS_SNR_VAL = 25.0
GPS_X_OFF = 0.75
SCREEN_BRIGHTNESS = 0.6   #不同环境可调。夜间10%~30%，日常室内30%~60%，户外强光60%~90%
NET_WIFI_ENABLED = 1      # 不同环境可调
NET_DATA_THROUGHPUT = 1.5 # 不同环境可调。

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
    # 1. 将 SOC (0-1) 转换为 SOC (0-100)
    x = soc_ratio * 100.0

    # 2. 定义系数
    a = 0.000000915
    b = -0.000126
    c = 0.00925
    d = 1.35
    e = 3620.0

    # 3. 计算 y (单位为 mV, 根据 e 的数量级判断)
    y_mv = (a * x**4) + (b * x**3) + (c * x**2) + (d * x) + e

    # 4. 转换为伏特 (V)
    v_volts = y_mv / 1000.0

    return v_volts


# ==========================================
# 3. 其他子模型计算函数
# ==========================================

def get_cpu_power_raw(util_ratio):
    if 0.8 <= util_ratio <= 1.0: p_state = 443.0
    elif 0.4 <= util_ratio < 0.8: p_state = 390.0
    elif 0.1 <= util_ratio < 0.4: p_state = 330.0
    else: p_state = 220.0
    term_active = CPU_P_ACTIVE * util_ratio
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
    # --- 初始化 ---
    soc = 1.0
    current_temp = TEMP_ENV

    # 有效容量计算
    c_eff_mah = C_NEW_MAH * (1.0 - BATTERY_AGING_BETA * math.sqrt(BATTERY_CYCLE_N))

    t = 0.0
    history = {
        'time': [], 'soc': [], 'voltage': [],
        'power_total': [], 'temp': [], 'alpha': []
    }

    print(f"--- 仿真开始 (Voc 模型已更新) ---")
    print(f"初始 Voc: {get_voc(1.0):.4f} V")

    while soc > 0 and t < SIMULATION_DURATION:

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

    # --- 绘图 ---
    fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

    axs[0].plot(history['time'], history['soc'])
    axs[0].set_ylabel('SoC (%)')
    axs[0].set_title('Battery State of Charge')
    axs[0].grid(True)

    axs[1].plot(history['time'], history['voltage'], color='orange')
    axs[1].set_ylabel('Voltage (V)')
    axs[1].set_title(f'Terminal Voltage (Polynomial Fit)')
    axs[1].grid(True)

    axs[2].plot(history['time'], history['power_total'], color='green')
    axs[2].set_ylabel('Power (mW)')
    axs[2].set_title('Total Power Consumption')
    axs[2].grid(True)

    # 温度与 Alpha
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
    plt.show()

if __name__ == "__main__":
    run_simulation()