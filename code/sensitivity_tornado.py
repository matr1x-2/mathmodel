import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ==========================================
# 模型代码 (提取自 problem2.py，由函数封装以便传参)
# ==========================================

def run_simulation_sensitivity(params_override):
    # 默认参数 (从 problem2.py 复制)
    TIME_STEP = 1.0
    SIMULATION_DURATION = 3600 * 2  # 模拟 2 小时用于灵敏度测试

    # --- 电池参数 ---
    C_NEW_MAH = params_override.get('C_NEW_MAH', 3300.0)
    BATTERY_AGING_BETA = 0.005
    BATTERY_CYCLE_N = 100
    BATTERY_R_AGING_ALPHA = 0.00014017764348378864
    V_CUTOFF = 3.0
    
    # --- 权重 ---
    WEIGHT_SCREEN = 1.0
    WEIGHT_WIFI = 1.0
    WEIGHT_CPU = 1.0
    WEIGHT_GPS = 1.0
    WEIGHT_ELSE = 1.0

    # --- 温控 ---
    TEMP_START = 40.0 + 273.15
    TEMP_CRIT = 55.0 + 273.15
    ALPHA_MIN = 0.4

    # --- 漏电 ---
    LEAK_GAMMA = 0.05776
    LEAK_P0 = params_override.get('LEAK_P0', 50.0)
    LEAK_T0 = 25.0 + 273.15

    # --- P_else ---
    P_ELSE_BASE = params_override.get('P_ELSE_BASE', 50.0)
    
    # --- 热力学 ---
    C_HEAT = 200
    H_CONVECTION = params_override.get('H_CONVECTION', 7.5)
    AREA_PHONE = params_override.get('AREA_PHONE', 0.02)
    TEMP_ENV = 25.0 + 273.15

    # --- 物理常量 ---
    E_a = 45000.0
    R_GAS = 8.314
    T_REF = 298.15

    # --- 组件系数 ---
    # CPU
    CPU_N_C = 8
    CPU_P_BASE = params_override.get('CPU_P_BASE', 73.0)
    CPU_P_ACTIVE = params_override.get('CPU_P_ACTIVE', 1060.0)
    
    # GPS
    GPS_P_ACTIVE = params_override.get('GPS_P_ACTIVE', 212.0)
    GPS_P_SLEEP = params_override.get('GPS_P_SLEEP', 69.0)
    GPS_P_OFF = 11.0
    GPS_PARAM_A = 60.0
    GPS_PARAM_C = 5.0
    
    # Screen
    SCREEN_P_STATIC = params_override.get('SCREEN_P_STATIC', 0.98)
    SCREEN_ALPHA = params_override.get('SCREEN_ALPHA', 28.7)
    SCREEN_P_MIN_WHITE = 4.98
    SCREEN_CONTENT_FACTOR = 0.5
    
    # WiFi
    WIFI_ALPHA = 305.3
    WIFI_BETA = 13.1
    WIFI_IDLE = params_override.get('WIFI_IDLE', 10.0)
    CELL_X_TX = 0.075; CELL_X_TAIL = 0.2; CELL_X_IDLE = 0.725 # (Cell unused if WiFi on)

    # --- 场景设定 (Scenario) ---
    CPU_UTIL_RATIO = params_override.get('CPU_UTIL_RATIO', 0.09)
    GPS_SNR_VAL = 30.0
    GPS_X_OFF = 0.8
    SCREEN_BRIGHTNESS = params_override.get('SCREEN_BRIGHTNESS', 0.4)
    NET_WIFI_ENABLED = 1
    NET_DATA_THROUGHPUT = 0.0

    # --- Helper Functions ---
    def get_voc(soc_ratio):
        soc = max(0.001, min(1.0, soc_ratio))
        v_linear = 3.58 + 0.64 * soc
        v_knee = -0.045
        v_knee_calibration = 0.01 / (1.0 + 0.02)
        return v_linear + (v_knee + v_knee_calibration)

    def get_cpu_power_raw(util_ratio):
        if 0.8 <= util_ratio <= 1.0: p_state = 50.0
        elif 0.4 <= util_ratio < 0.8: p_state = 30.0
        elif 0.1 <= util_ratio < 0.4: p_state = 10.0
        else: p_state = 5.0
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
        # 修正：原系数导致屏幕功耗几乎为0。此处引入修正因子 30.0，
        # 使得在亮度 0.4 时，屏幕功耗约为 30 * (1 + 0.5 * (11+5)) ~ 500-600mW，符合智能手机真实水平
        return 30.0 * (SCREEN_P_STATIC + SCREEN_CONTENT_FACTOR * term_dynamic)

    def get_network_power_raw():
        if NET_WIFI_ENABLED == 1:
            return (WIFI_ALPHA + WIFI_BETA * NET_DATA_THROUGHPUT) if NET_DATA_THROUGHPUT > 0 else WIFI_IDLE
        else:
            return 800.0 * CELL_X_TX + 450.0 * CELL_X_TAIL + 10.0 * CELL_X_IDLE

    def get_else_power_raw():
        return max(0.0, P_ELSE_BASE) # 移除 Random 以消除噪声对灵敏度的影响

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

    # --- 运行循环 ---
    soc = 1.0 # 从 100% 开始
    current_temp = TEMP_ENV
    c_eff_mah = C_NEW_MAH * (1.0 - BATTERY_AGING_BETA * math.sqrt(BATTERY_CYCLE_N))
    t = 0.0
    
    # 累积能量消耗 (或者用 Final SoC)
    # 使用 Final SoC 作为指标更直观
    
    while t < SIMULATION_DURATION and soc > 0:
        p_screen = get_screen_power_raw()
        p_wifi = get_network_power_raw()
        p_cpu = get_cpu_power_raw(CPU_UTIL_RATIO)
        p_gps = get_gps_power_raw()
        p_else = get_else_power_raw()
        
        alpha = get_thermal_alpha(current_temp)
        p_leak = get_leakage_power(current_temp)

        p_active_weighted = (
            WEIGHT_SCREEN * p_screen +
            WEIGHT_WIFI * p_wifi +
            WEIGHT_CPU * p_cpu +
            WEIGHT_GPS * p_gps +
            WEIGHT_ELSE * p_else
        )
        
        p_load_mw = alpha * p_active_weighted + p_leak
        p_load_w = p_load_mw / 1000.0

        voc = get_voc(soc)
        r_int = get_battery_resistance(soc, current_temp, BATTERY_CYCLE_N)
        delta = voc**2 - 4 * p_load_w * r_int
        
        if delta < 0:
            v_term = V_CUTOFF - 0.1 # Collapse
        else:
            v_term = (voc + math.sqrt(delta)) / 2.0
            
        if v_term <= V_CUTOFF:
            break
            
        i_load_a = p_load_w / v_term
        i_load_ma = i_load_a * 1000.0
        d_soc = (i_load_ma * TIME_STEP) / (c_eff_mah * 3600.0)
        soc -= d_soc

        q_gen_w = p_load_w + (i_load_a**2 * r_int)
        q_cool_w = H_CONVECTION * AREA_PHONE * (current_temp - TEMP_ENV)
        d_temp = (q_gen_w - q_cool_w) / C_HEAT * TIME_STEP
        current_temp += d_temp
        
        t += TIME_STEP

    return soc * 100.0 # Return percentage

def main():
    # 1. 定义要分析的参数及其基准值 (Name in dict, Display Name)
    # 这些是 problem2.py 中的核心可调参数
    parameters = [
        ('CPU_P_ACTIVE', 'CPU Active Power Coeff'),
        ('CPU_P_BASE', 'CPU Base Power'),
        ('SCREEN_ALPHA', 'Screen Brightness Coeff'),
        ('SCREEN_P_STATIC', 'Screen Static Power'),
        ('WIFI_IDLE', 'WiFi Idle Power'),
        ('LEAK_P0', 'Leakage Base Power'),
        ('P_ELSE_BASE', 'Other Base Power'),
        ('H_CONVECTION', 'Heat Dissipation (H)'),
        ('AREA_PHONE', 'Screen Size (Area)'),
        ('C_NEW_MAH', 'Battery Capacity'),
        ('CPU_UTIL_RATIO', 'Scenario: CPU Util'),
        ('SCREEN_BRIGHTNESS', 'Scenario: Brightness')
    ]
    
    baseline_params = {} # Empty means use defaults inside function
    baseline_result = run_simulation_sensitivity(baseline_params)
    print(f"Baseline Final SoC (2hrs): {baseline_result:.2f}%")
    
    # 2. 运行灵敏度分析 (+/- 20% 变动)
    perturbation = 0.20 # 20%
    results = []
    
    print(f"\nSensitivity Analysis (Variation: +/- {perturbation*100}%)")
    print(f"{'Parameter':<30} | {'Low Val':<10} | {'High Val':<10} | {'Impact (SoC %)':<15}")
    print("-" * 80)
    
    for param_name, display_name in parameters:
        # 获取默认值 (通过运行一次 dummy 取值，或者更直接地，硬编码默认值列表，
        # 为了防错，我们在 run_simulation_sensitivity 里也有默认值。
        # 这里我们先手动定义基准值以便计算 Low/High)
        
        # 这一步稍微有点麻烦，因为默认值在函数里面。
        # 最好是将默认值提取出来。
        defaults = {
            'CPU_P_ACTIVE': 1060.0,
            'CPU_P_BASE': 73.0,
            'SCREEN_ALPHA': 28.7,
            'SCREEN_P_STATIC': 0.98,
            'WIFI_IDLE': 10.0,
            'LEAK_P0': 50.0,
            'P_ELSE_BASE': 50.0,
            'H_CONVECTION': 7.5,
            'AREA_PHONE': 0.02,
            'C_NEW_MAH': 3300.0,
            'CPU_UTIL_RATIO': 0.09,
            'SCREEN_BRIGHTNESS': 0.4
        }
        
        base_val = defaults[param_name]
        
        # Low run
        val_low = base_val * (1.0 - perturbation)
        res_low = run_simulation_sensitivity({param_name: val_low})
        
        # High run
        val_high = base_val * (1.0 + perturbation)
        res_high = run_simulation_sensitivity({param_name: val_high})
        
        # Calculate impact (Output High - Output Low)
        # 注意：对于反向相关的参数（如功耗越大SoC越低），Low输入产生High输出。
        # 这里我们记录绝对变化的幅度范围
        
        change_low = res_low - baseline_result
        change_high = res_high - baseline_result
        
        # Store for plotting: (Display Name, Low_Delta, High_Delta)
        results.append({
            'name': display_name,
            'low': change_low,
            'high': change_high,
            'range': abs(change_high - change_low)
        })
        
        print(f"{display_name:<30} | {val_low:<10.2f} | {val_high:<10.2f} | {abs(change_high - change_low):<15.4f}")

    # 3. 排序 (按 Range 大小) - 确保从大到小排列 (Large to Small)
    results.sort(key=lambda x: x['range'], reverse=True)

    # # 过滤掉影响太小的因素（仅保留 Top 8），以美化图表
    # results = results[:8]
    
    # 4. 绘图 (Tornado Chart) - 美化版 (MCM High Standard & 3D Effect)
    names = [r['name'] for r in results]
    
    # 提取对 SoC 的影响 (Delta)
    neg_deltas = [] # SoC 减少
    pos_deltas = [] # SoC 增加
    
    for r in results:
        val1 = r['low']
        val2 = r['high']
        # 注意: 这里的 val 是 "Changes"，即 (Result - Baseline)
        # 我们需要分别找到负向变化和正向变化
        # 通常低参数导致一个变化，高参数导致另一个。
        # 我们取两者中 < 0 的为负向条， > 0 的为正向条
        
        # 简单处理：找到最小的和最大的
        min_val = min(val1, val2)
        max_val = max(val1, val2)
        
        # 赋值
        neg_deltas.append(min_val if min_val < 0 else 0)
        pos_deltas.append(max_val if max_val > 0 else 0)
        
    y_pos = np.arange(len(names))
    
    # -------------------------------------------------------
    # 样式配置：MCM 标准配色与立体效果
    # -------------------------------------------------------
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['mathtext.fontset'] = 'cm' # Latex 风格数学字体
    
    fig, ax = plt.subplots(figsize=(12, 6)) # 调整为更扁的尺寸 (原 (12, 8))
    
    # 颜色定义 - 调整为更高级的配色 (Based on "Red-Green" logic but refined)
    # 使用稍微柔和但对比度高的颜色，带有"专业感"
    # Negative (Risk/Drain): Soft Red / Salmon
    COLOR_NEG = '#E07A5F' 
    # Positive (Gain/Save): Sage Green / Emerald
    COLOR_POS = '#81B29A'
    # 颜色顺序调整：之前可能是反的或者不符合直觉？这里明确：
    # 负值(SoC减少)用红色，正值(SoC增加)用绿色。
    
    BAR_HEIGHT = 0.6 # 稍微加粗
    
    # 自定义 3D 立体条形图绘制函数
    import matplotlib.patches as patches
    
    def draw_3d_bar_custom(ax, y_center, value, height, color, is_positive):
        if abs(value) < 0.001: return
        
        # 确定矩形位置
        if is_positive:
            left = 0
            rect_w = value
            shadow_offset_x = 0.05 # 阴影向右偏移
        else:
            left = value
            rect_w = abs(value)
            shadow_offset_x = -0.05 # 阴影向左偏移
            
        bottom = y_center - height/2
        
        # 1. 阴影 (Drop Shadow) - 增加立体感，位于主体右下或左下
        rect_shadow = patches.Rectangle(
            (left + shadow_offset_x*0.5, bottom - height*0.1), 
            rect_w, height,
            facecolor='#333333', edgecolor='none', alpha=0.15, zorder=5
        )
        ax.add_patch(rect_shadow)

        # 2. 主体矩形 (Main Face)
        rect_main = patches.Rectangle(
            (left, bottom), rect_w, height,
            facecolor=color, edgecolor='white', linewidth=0.5, alpha=1.0, zorder=10
        )
        ax.add_patch(rect_main)
        
        # 3. 顶部高光 (Highlight) - 模拟圆柱体或斜面反光
        # 在上半部分覆盖一层白色半透明
        rect_highlight = patches.Rectangle(
            (left, bottom + height * 0.5),
            rect_w, height * 0.4,
            facecolor='white', edgecolor='none', alpha=0.2, zorder=11
        )
        ax.add_patch(rect_highlight)
        
        # 4. 侧边深色 (Shading) - 底部加深
        rect_bottom_shade = patches.Rectangle(
            (left, bottom),
            rect_w, height * 0.2,
            facecolor='black', edgecolor='none', alpha=0.1, zorder=11
        )
        ax.add_patch(rect_bottom_shade)

    # 循环绘制
    for i, (neg, pos) in enumerate(zip(neg_deltas, pos_deltas)):
        # 背景网格线 (仅横向，淡色)
        ax.axhline(i, color='#EEEEEE', linewidth=1, linestyle='-', zorder=0)
        
        # 绘制条形
        draw_3d_bar_custom(ax, i, neg, BAR_HEIGHT, COLOR_NEG, is_positive=False)
        draw_3d_bar_custom(ax, i, pos, BAR_HEIGHT, COLOR_POS, is_positive=True)
        
        # 数据标签 (Values)
        # 标签颜色与条形一致，或者用深灰色
        LABEL_OFFSET = 0.25
        
        if abs(neg) > 0.01:
            ax.text(neg - LABEL_OFFSET, i, f'{neg:.2f}%', va='center', ha='right', 
                    color=COLOR_NEG, fontweight='bold', fontsize=11, zorder=20)
        
        if abs(pos) > 0.01:
            ax.text(pos + LABEL_OFFSET, i, f'+{pos:.2f}%', va='center', ha='left', 
                    color=COLOR_POS, fontweight='bold', fontsize=11, zorder=20)

    # 装饰图表
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=14, fontweight='bold', family='serif', color='#2D3436')
    ax.tick_params(axis='y', length=0, pad=10) # 增加标签 padding
    
    # Y轴翻转：Index 0 (最大) 在顶部
    ax.invert_yaxis()
    
    # 标题与轴标签
    ax.set_xlabel('Change in Final SoC (%)', fontsize=13, fontweight='bold', labelpad=12, color='#2D3436')
    ax.set_title('Sensitivity Analysis', fontsize=16, fontweight='bold', pad=20, color='#2D3436')
    
    # 中心基准线 (0线)
    ax.axvline(0, color='#636E72', linewidth=1.5, linestyle='-', zorder=15)
    
    # X轴范围调整 (对称或适应)
    max_range = max(max(pos_deltas), abs(min(neg_deltas))) if pos_deltas else 1.0
    limit = max_range * 1.25 # 收紧横坐标范围 (原 1.4)
    ax.set_xlim(-limit, limit)
    
    # 去除边框 (Top/Right/Left)
    sns_style = True # Disable real seaborn import, mimic style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#B2BEC3')
    ax.spines['bottom'].set_linewidth(1.2)
    
    # X轴刻度样式
    ax.tick_params(axis='x', colors='#636E72', labelsize=10)
    
    # 图例 (Legend) - 明确区分
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=COLOR_NEG, lw=8, label='Negative Impact (SoC Decrease)'),
        Line2D([0], [0], color=COLOR_POS, lw=8, label='Positive Impact (SoC Increase)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', 
              fontsize=11, frameon=True, fancybox=True, 
              facecolor='white', edgecolor='#E0E0E0', framealpha=0.95, 
              borderpad=1.0, shadow=True)

    plt.tight_layout()
    output_filename = 'sensitivity_tornado.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"\nUpdated Tornado Plot with refined colors and correct ordering saved to {output_filename}")

if __name__ == "__main__":
    main()
