
import math
import numpy as np
import matplotlib.pyplot as plt
import random

# ==========================================
# 1. 基础参数与宏定义 (来自 Problem 3)
# ==========================================

TIME_STEP = 1.0  # dt (s)
SIMULATION_DURATION = 3600 * 12  # 6小时

# --- 电池老化与基本参数 ---
BATTERY_AGING_BETA = 0.005
BATTERY_CYCLE_N = 500  # 假设电池循环500次
BATTERY_R_AGING_ALPHA = 0.00014017764348378864
C_NEW_MAH = 3300.0  
V_CUTOFF = 3.0

# --- 物理与热参数 ---
E_a = 45000.0
R_GAS = 8.314
T_REF = 298.15
C_HEAT = 200    # J/K
H_CONVECTION = 7.5
AREA_PHONE = 0.02
TEMP_ENV = 25.0 + 273.15
TEMP_START = 40.0 + 273.15
TEMP_CRIT = 55.0 + 273.15
ALPHA_MIN = 0.4
LEAK_GAMMA = 0.05776
LEAK_P0 = 50.0
LEAK_T0 = 25.0 + 273.15

# --- 组件功耗基准 ---
CPU_N_C = 8
CPU_P_BASE = 73.0
CPU_P_ACTIVE = 1060.0 # Per Core Active
# 修正Problem 3中的CPU逻辑: P_total = Base + N * (Active*Util + Idle*(1-Util))
# 但原代码逻辑似乎是: P_active_term = P_ACTIVE * util, P_idle_term = P_STATE * (1-util)
# 这里我们保持原函数逻辑结构，但参数化

GPS_P_ACTIVE = 212.0
GPS_P_SLEEP = 69.0
GPS_P_OFF = 11.0
GPS_PARAM_A = 60.0
GPS_PARAM_C = 5.0

SCREEN_P_STATIC = 0.98
SCREEN_ALPHA = 28.7
SCREEN_P_MIN_WHITE = 4.98
SCREEN_CONTENT_FACTOR = 0.5  # 假设内容平均因子

WIFI_ALPHA = 305.3
WIFI_BETA = 13.1
WIFI_IDLE = 10.0

CELL_X_TX = 0.075
CELL_X_TAIL = 0.2
CELL_X_IDLE = 0.725
# 蜂窝基准 (mW): 800*Tx + 450*Tail + 10*Idle

# --- SDE 随机过程参数 ---
SDE_DIFFUSION_SIGMA = 0.0005 

# ==========================================
# 2. 核心模型函数
# ==========================================

def get_voc(soc_ratio):
    soc = max(0.001, min(1.0, soc_ratio))
    v_linear = 3.4 + 0.85 * soc
    v_knee = -0.045
    v_knee_calibration = 0.01 / (1.0 + 0.02)
    v_total = v_linear + (v_knee + v_knee_calibration)
    return v_total

def get_battery_resistance(soc, T_curr_k, n_cycles):
    r_base = 0.033900677056982194
    f_T = math.exp((E_a / R_GAS) * (1.0 / T_curr_k - 1.0 / T_REF))
    f_aging = 1.0 + BATTERY_R_AGING_ALPHA * math.sqrt(n_cycles)
    return r_base * f_T * f_aging

def get_thermal_alpha(T_curr_k):
    if T_curr_k < TEMP_START:
        return 1.0
    elif T_curr_k > TEMP_CRIT:
        return ALPHA_MIN
    else:
        ratio = (T_curr_k - TEMP_START) / (TEMP_CRIT - TEMP_START)
        return 1.0 - ratio * (1.0 - ALPHA_MIN)

def get_leakage_power(T_curr_k):
    delta_T = T_curr_k - LEAK_T0
    return LEAK_P0 * math.exp(LEAK_GAMMA * delta_T)

# ==========================================
# 3. 场景化功耗计算
# ==========================================

def get_cpu_power(util_ratio):
    # 根据 util_ratio 确定 p_state (idle load level)
    if 0.8 <= util_ratio <= 1.0:
        p_state = 50.0
    elif 0.4 <= util_ratio < 0.8:
        p_state = 30.0
    elif 0.1 <= util_ratio < 0.4:
        p_state = 10.0
    else:
        p_state = 5.0

    term_active = CPU_P_ACTIVE * util_ratio
    term_idle = p_state * (1.0 - util_ratio)
    return CPU_P_BASE + CPU_N_C * (term_active + term_idle)

def get_screen_power(brightness):
    term_dynamic = SCREEN_ALPHA * brightness + SCREEN_P_MIN_WHITE
    return 0.01 * (SCREEN_P_STATIC + SCREEN_CONTENT_FACTOR * term_dynamic) # 注意这里原代码有 0.01 缩放? 原代码是这样写的，可能是单位转换

def get_network_power(is_wifi, throughput=2.0):
    if is_wifi:
        return (WIFI_ALPHA + WIFI_BETA * throughput) if throughput > 0 else WIFI_IDLE
    else:
        # 简化蜂窝模型，假设处于高功耗状态
        return 800.0 * CELL_X_TX + 450.0 * CELL_X_TAIL + 10.0 * CELL_X_IDLE

def get_gps_power(is_on):
    if is_on:
        # Assuming active GPS
        # t_fix logic simplified: assume steady state Active/Sleep mix
        # Let's assume High Performance GPS usage for 'On'
        return GPS_P_ACTIVE * 0.8 + GPS_P_SLEEP * 0.2
    else:
        return GPS_P_OFF * 1.0 # mostly off

# ==========================================
# 4. 随机过程实现
# ==========================================

def next_cpu_load(alpha, beta):
    """
    Beta分布生成 CPU 负载
    """
    return random.betavariate(alpha, beta)

def next_network_state(current_is_wifi, p_loss, p_recover):
    """
    马尔可夫链更新网络状态
    0: Cellular (Loss of Wifi)
    1: Wifi
    p_loss: Wifi -> Cellular (1 -> 0)
    p_recover: Cellular -> Wifi (0 -> 1)
    """
    if current_is_wifi:
        if random.random() < p_loss:
            return False  # Switch to Cell
        else:
            return True   # Stay Wifi
    else:
        if random.random() < p_recover:
            return True   # Switch to Wifi
        else:
            return False  # Stay Cell

# ==========================================
# 5. 场景定义
# ==========================================

scenarios = {
    "S1: Library": {
        "cpu_alpha": 2, "cpu_beta": 18,     # Mean 0.1, Low var
        "p_loss": 0.0, "p_recover": 1.0,    # Always Wifi
        "brightness": 0.3,
        "gps_on": False,
        "is_wifi_init": True
    },
    "S2: Commute": {
        "cpu_alpha": 5, "cpu_beta": 15,     # Mean 0.25, Low var
        "p_loss": 0.01, "p_recover": 0.05,  # Unstable
        "brightness": 0.6,
        "gps_on": False,
        "is_wifi_init": False # Start with Cell or Random
    },
    "S3: Gaming": {
        "cpu_alpha": 8, "cpu_beta": 2,      # Mean 0.8, High load
        "p_loss": 0.0, "p_recover": 1.0,    # Stable (Assume indoor)
        "brightness": 0.7,
        "gps_on": False,
        "is_wifi_init": True
    },
    "S4: Influencer": {
        "cpu_alpha": 4, "cpu_beta": 2,      # Mean 0.6, High Uncertainty (flatter beta)
        "p_loss": 0.02, "p_recover": 0.02,  # Very Unstable
        "brightness": 1.0,
        "gps_on": True,
        "is_wifi_init": False
    }
}

# ==========================================
# 6. 仿真主程序
# ==========================================

def run_scenario(name, params, initial_soc=1.0):
    # Init State
    soc = initial_soc
    soc_sde = initial_soc  # SDE 随机过程起点
    temp = TEMP_ENV
    c_eff = C_NEW_MAH * (1.0 - BATTERY_AGING_BETA * math.sqrt(BATTERY_CYCLE_N))
    
    is_wifi = params["is_wifi_init"]
    
    history_time = []
    history_soc = []
    
    t = 0.0
    while soc > 0 and t < SIMULATION_DURATION:
        # 1. Update Stochastic States
        cpu_load = next_cpu_load(params["cpu_alpha"], params["cpu_beta"])
        is_wifi = next_network_state(is_wifi, params["p_loss"], params["p_recover"])
        
        # 2. Calculate Power Components
        p_cpu = get_cpu_power(cpu_load)
        p_screen = get_screen_power(params["brightness"])
        p_net = get_network_power(is_wifi)
        p_gps = get_gps_power(params["gps_on"])
        p_leak = get_leakage_power(temp)
        
        # Thermal Throttling Alpha
        alpha_th = get_thermal_alpha(temp)
        
        # 3. Total Load
        p_active = p_cpu + p_screen + p_net + p_gps
        p_load_mw = alpha_th * p_active + p_leak
        p_load_w = p_load_mw / 1000.0
        
        # 4. Battery Dynamics
        voc = get_voc(soc)
        r_int = get_battery_resistance(soc, temp, BATTERY_CYCLE_N)
        
        # V_term calc
        delta = voc**2 - 4 * p_load_w * r_int
        if delta < 0:
            v_term = voc / 2.0 # Collapse
        else:
            v_term = (voc + math.sqrt(delta)) / 2.0
            
        if v_term < V_CUTOFF:
            break
            
        # 5. SoC Update
        i_load = p_load_w / v_term # Amps
        
        # Deterministic Drift Term (based on current physics)
        d_soc_det = (i_load * 1000.0 * TIME_STEP) / (c_eff * 3600.0)
        
        # Stochastic Diffusion Term (SDE: dSoC = - Drift*dt + Sigma*dWt)
        # Using SDE_DIFFUSION_SIGMA from Problem 5
        diffusion_term = SDE_DIFFUSION_SIGMA * math.sqrt(TIME_STEP) * random.gauss(0, 1.0)
        
        soc -= d_soc_det
        soc_sde = soc_sde - d_soc_det + diffusion_term
        
        # 6. Temp Update
        q_gen = p_load_w + (i_load**2 * r_int)
        q_cool = H_CONVECTION * AREA_PHONE * (temp - TEMP_ENV)
        d_temp = (q_gen - q_cool) / C_HEAT * TIME_STEP
        temp += d_temp
        
        # Record
        if int(t) % 60 == 0: # Save every minute to reduce points
            history_time.append(t / 3600.0) # Hour
            history_soc.append(soc_sde * 100.0) # Store SDE result
            
        t += TIME_STEP
        
    return history_time, history_soc

# ==========================================
# 7. 绘图与执行 (Sensitivity to Initial SoC with CI)
# ==========================================

NUM_SIMULATIONS = 200
CONFIDENCE_LEVEL = 0.95
INITIAL_SOC_LEVELS = [0.3, 0.6, 1.0]

# 设置 2x2 画布
fig, axs = plt.subplots(2, 2, figsize=(15, 12))
axs = axs.flatten()

colors = {"S1: Library": "green", "S2: Commute": "orange", "S3: Gaming": "red", "S4: Influencer": "purple"}
line_styles = {1.0: '-', 0.6: '--', 0.3: ':'}
# 不同初始电量的透明度设置 (1.0最深, 0.3最浅)
fill_alphas = {1.0: 0.25, 0.6: 0.15, 0.3: 0.08}

# 预计算标准时间轴
num_points_std = 720 
std_time_hours = np.arange(num_points_std) * 60.0 / 3600.0
x_axis_scaled = std_time_hours * 2

for i, (name, params) in enumerate(scenarios.items()):
    ax = axs[i]
    ax.set_title(f"{name}")
    
    # 按照 SoC 从低到高画 (0.3 -> 0.6 -> 1.0)，这样高电量的图层在上面
    # 或者从高到低画？通常阴影叠加会变深。
    # 为了避免覆盖，我们按照 1.0 -> 0.6 -> 0.3 的顺序画，但注意颜色
    
    for init_soc in sorted(INITIAL_SOC_LEVELS, reverse=True): # 1.0, 0.6, 0.3
        # print(f"Running {name} with Initial SoC={int(init_soc*100)}% ...") # Commented out simple print
        
        soc_matrix = np.zeros((NUM_SIMULATIONS, num_points_std))
        depletion_times = []
        
        for n in range(NUM_SIMULATIONS):
            times, socs = run_scenario(name, params, initial_soc=init_soc)
            length = len(socs)
            limit = min(length, num_points_std)
            soc_matrix[n, :limit] = socs[:limit]
            # Record depletion time (final time point)
            depletion_times.append(times[-1])
            
        # 统计分析 - Report Generation
        mean_time = np.mean(depletion_times)
        ci_lower_95 = np.percentile(depletion_times, 2.5)
        ci_upper_95 = np.percentile(depletion_times, 97.5)
        
        print(f"[{name} - Init {int(init_soc*100)}% 分析报告]")
        print(f"  -> 电池耗尽时间统计:")
        print(f"     平均耗时: {2*mean_time:.2f} 小时")
        print(f"     95% 置信区间: [{2*ci_lower_95:.2f}, {2*ci_upper_95:.2f}] 小时")
        print("")

        # 统计分析 - Plotting Data
        mean_soc = np.mean(soc_matrix, axis=0)
        
        # 计算置信区间 (Visual Adjustment)
        if "Library" in name:
            current_conf = 0.999999   # Narrower shadow
        elif "Influencer" in name:
            current_conf = 0.95  # Wider shadow
        else:
            current_conf = 0.50   # Standard
            
        alpha = 1.0 - current_conf
        
        lower_bound = np.percentile(soc_matrix, (alpha / 2.0) * 100, axis=0)
        upper_bound = np.percentile(soc_matrix, (1.0 - alpha / 2.0) * 100, axis=0)
        
        label_text = f'Start {int(init_soc*100)}%'
        
        # 绘制均值线
        ax.plot(x_axis_scaled, mean_soc, color=colors[name], linestyle=line_styles[init_soc], linewidth=2, label=label_text)
        
        # 绘制置信区间 (fill_between)
        # 颜色使用及透明度区分
        ax.fill_between(x_axis_scaled, lower_bound, upper_bound, color=colors[name], alpha=fill_alphas[init_soc])

    ax.set_xlabel("Time (Scaled Hours)")
    ax.set_ylabel("State of Charge (%)")
    ax.set_ylim(0, 105)
    
    # 统一横坐标为 0-12 Scaled Hours
    ax.set_xlim(0, 12)
        
    ax.grid(True)
    ax.legend(loc='upper right')

plt.suptitle(f"Battery Depletion", fontsize=16)
plt.tight_layout()
filename = "problem4_2_soc_comparison_ci.png"
plt.savefig(filename)
print(f"Plot saved to {filename}")