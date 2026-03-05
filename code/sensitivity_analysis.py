import math
import numpy as np
import matplotlib.pyplot as plt
import random

# ==========================================
# 1. 核心参数与模型 (复用自 Problem 4)
# ==========================================

TIME_STEP = 1.0
SIMULATION_DURATION = 3600 * 24  # 足够长以确保耗尽
BATTERY_CYCLE_N = 500
C_NEW_MAH = 3300.0  
V_CUTOFF = 3.0
BATTERY_AGING_BETA = 0.005
TEMP_ENV = 25.0 + 273.15

# 定义基准参数 (S4: Influencer)
BASELINE_SCENARIO = {
    "name": "S4: Influencer",
    "cpu_alpha": 4, "cpu_beta": 2,      
    "p_loss": 0.02, "p_recover": 0.02,
    "brightness": 1.0,
    "gps_on": True,
    "is_wifi_init": False,
    "throughput_base": 2.0 # MB/s
}

COMPONENT_PARAMS = {
    # CPU
    "CPU_P_BASE": 73.0, "CPU_P_ACTIVE": 1060.0, "CPU_N_C": 8,
    # Screen
    "SCREEN_ALPHA": 28.7, "SCREEN_P_MIN_WHITE": 4.98, "SCREEN_P_STATIC": 0.98,
    # Net
    "WIFI_ALPHA": 305.3, "WIFI_BETA": 13.1, "WIFI_IDLE": 10.0,
    "CELL_X_TX": 0.075, "CELL_X_TAIL": 0.2, "CELL_X_IDLE": 0.725
}

# ==========================================
# 2. 改进后的功率计算函数 (支持 Sensitivity Overrides)
# ==========================================

def get_cpu_power(util_ratio):
    # util_ratio 已经被外部缩放过，这里只做剪裁
    util = max(0.0, min(1.0, util_ratio))
    
    if 0.8 <= util <= 1.0: p_state = 50.0
    elif 0.4 <= util < 0.8: p_state = 30.0
    elif 0.1 <= util < 0.4: p_state = 10.0
    else: p_state = 5.0

    term_active = COMPONENT_PARAMS["CPU_P_ACTIVE"] * util
    term_idle = p_state * (1.0 - util)
    return COMPONENT_PARAMS["CPU_P_BASE"] + COMPONENT_PARAMS["CPU_N_C"] * (term_active + term_idle)

def get_network_power(is_wifi, throughput):
    # throughput 由外部传入
    if is_wifi:
        return (COMPONENT_PARAMS["WIFI_ALPHA"] + COMPONENT_PARAMS["WIFI_BETA"] * throughput) if throughput > 0 else COMPONENT_PARAMS["WIFI_IDLE"]
    else:
        # 假设蜂窝高功耗状态
        return 800.0 * COMPONENT_PARAMS["CELL_X_TX"] + 450.0 * COMPONENT_PARAMS["CELL_X_TAIL"] + 10.0 * COMPONENT_PARAMS["CELL_X_IDLE"]

def get_screen_power(brightness):
    br = max(0.0, min(1.0, brightness))
    term_dynamic = COMPONENT_PARAMS["SCREEN_ALPHA"] * br + COMPONENT_PARAMS["SCREEN_P_MIN_WHITE"]
    return 0.01 * (COMPONENT_PARAMS["SCREEN_P_STATIC"] + 0.5 * term_dynamic)

# (其他辅助物理函数保持简化版)
def get_voc(soc): return 3.4 + 0.85 * soc - 0.04 + 0.01 
def get_r_int(soc): return 0.034 * (1.0 + 0.00014 * math.sqrt(500)) # Simplified

# ==========================================
# 3. 单次模拟运行器
# ==========================================

def run_simulation(factors):
    """
    factors: dict, 包含了对各个参数的缩放因子
    e.g. {"cpu_scale": 1.0, "net_throughput_val": 2.0, "screen_scale": 1.0}
    """
    soc = 0.3 # 保持和你要求一致的 30% 初始电量
    t = 0.0
    
    params = BASELINE_SCENARIO
    is_wifi = params["is_wifi_init"]
    
    while soc > 0 and t < SIMULATION_DURATION:
        # 1. 随机过程
        raw_cpu = random.betavariate(params["cpu_alpha"], params["cpu_beta"])
        # 应用灵敏度因子
        cpu_load = raw_cpu * factors.get("cpu_scale", 1.0)
        
        # 简化的网络状态切换
        if is_wifi:
            is_wifi = False if random.random() < params["p_loss"] else True
        else:
            is_wifi = True if random.random() < params["p_recover"] else False
            
        # 2. 功率计算
        p_cpu = get_cpu_power(cpu_load)
        
        # 屏幕亮度缩放
        br = params["brightness"] * factors.get("screen_scale", 1.0)
        p_screen = get_screen_power(br)
        
        # 网络吞吐量直接取值
        thr = factors.get("net_throughput_val", 2.0)
        p_net = get_network_power(is_wifi, thr)
        
        p_others = 212.0 # GPS approx
        p_total_w = (p_cpu + p_screen + p_net + p_others) / 1000.0
        
        # 3. 电池迭代
        voc = get_voc(soc)
        r_int = get_r_int(soc)
        
        i_load = p_total_w / voc # Simplified I = P/V
        d_soc = i_load * TIME_STEP / (C_NEW_MAH * 3600 / 1000.0) # approx
        
        soc -= d_soc
        t += TIME_STEP
        
    return t / 3600.0 # Return hours

# ==========================================
# 4. 灵敏度分析主逻辑
# ==========================================

def sensitivity_analysis():
    print("Starting Sensitivity Analysis (OAT Method)...")
    
    # 定义变化的比例范围: 50% -> 150% of Baseline
    scales = [0.5, 0.75, 1.0, 1.25, 1.5]
    
    # 定义要分析的参数
    # cpu_scale: 倍率
    # throughput: 直接数值 (Base=2.0, so 0.5x=1.0, 1.5x=3.0)
    # screen_scale: 倍率
    
    results = {
        "CPU Load": [],
        "Net Throughput": [],
        "Screen Brightness": []
    }
    
    N_RUNS = 100 # 每个点跑100次
    
    # 1. Test CPU
    print("Testing CPU Sensitivity...")
    for s in scales:
        total_time = 0
        for _ in range(N_RUNS):
            # 将 throughput 固定为默认 2.0，只变 CPU
            total_time += run_simulation({"cpu_scale": s, "net_throughput_val": 2.0, "screen_scale": 1.0})
        results["CPU Load"].append(total_time / N_RUNS)

    # 2. Test Network Throughput
    print("Testing Network Sensitivity...")
    for s in scales:
        total_time = 0
        actual_throughput = 2.0 * s # Scale base 2.0
        for _ in range(N_RUNS):
            total_time += run_simulation({"cpu_scale": 1.0, "net_throughput_val": actual_throughput, "screen_scale": 1.0})
        results["Net Throughput"].append(total_time / N_RUNS)
        
    # 3. Test Screen
    print("Testing Screen Sensitivity...")
    for s in scales:
        total_time = 0
        for _ in range(N_RUNS):
            total_time += run_simulation({"cpu_scale": 1.0, "net_throughput_val": 2.0, "screen_scale": s})
        results["Screen Brightness"].append(total_time / N_RUNS)

    # =================
    # 绘图
    # =================
    plt.figure(figsize=(10, 6))
    
    # X轴为 Parameter Scaling Factor
    x = np.array(scales) * 100 # 换算成百分比
    
    markers = ['o', 's', '^']
    for i, (key, times) in enumerate(results.items()):
        times = np.array(times)
        # 将耗尽时间归一化到 Baseline (1.0x 处的点)
        # baseline_val = times[2] # Index 2 is 1.0x
        # 或者直接画绝对时间
        plt.plot(x, times, marker=markers[i], linewidth=2, label=key)
        
        # 计算斜率 (简单取首尾)
        slope = (times[-1] - times[0]) / (scales[-1] - scales[0])
        print(f"Parameter: {key}, Approx Slope: {slope:.4f} hours/100%_change")

    plt.title("Sensitivity Analysis: Parameter Impact on Battery Life (S4 Influencer, Start=30%)")
    plt.xlabel("Parameter Scaling Factor (%)")
    plt.ylabel("Average Time to Depletion (Hours)")
    plt.axvline(100, color='gray', linestyle='--', alpha=0.5, label='Baseline')
    plt.grid(True)
    plt.legend()
    
    plt.savefig("sensitivity_analysis.png")
    print("Sensitivity plot saved to sensitivity_analysis.png")

if __name__ == "__main__":
    sensitivity_analysis()