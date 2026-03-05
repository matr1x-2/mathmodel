import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# --- 设置美赛 O 奖级绘图风格 ---
# 尝试使用 Times New Roman，如果不可用则回退到 serif
try:
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
except:
    pass

plt.rcParams['mathtext.fontset'] = 'stix'  # 公式字体风格
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

# --- 物理参数定义 ---
# 1. f_T(T) 参数
Ea = 40000  # 活化能 J/mol
R = 8.314   # 理想气体常数 J/(mol·K)
T_ref = 298.15  # 参考温度 25°C (K)

# 2. P_leak(T) 参数
P0 = 100    # mW, 基础漏电功率
T0 = 25     # reference temperature for leakage, usually same as T_ref in celsius
gamma = 0.05 # 漏电温度系数 (assumption, user didn't specify, typical value for semiconductor leakage exponential)

# 3. alpha(T) 参数
T_start = 40 # °C
T_crit = 55  # °C
alpha_min = 0.4

# 生成数据：范围 [-60, 70]
T_celsius = np.linspace(-60, 70, 1000)
T_kelvin = T_celsius + 273.15              

# --- 计算函数 ---

# 1. f(T) 计算公式: Arrhenius 关系
f_T = np.exp((Ea / R) * (1 / T_kelvin - 1 / T_ref))

# 2. P_leak(T) 计算公式
P_leak = P0 * np.exp(gamma * (T_celsius - T0))

# 3. alpha(T) 计算公式
def calculate_alpha(t):
    if t < T_start:
        return 1.0
    elif T_start <= t <= T_crit:
        return 1.0 - (1.0 - alpha_min) / (T_crit - T_start) * (t - T_start)
    else: # t > T_crit
        return alpha_min

alpha_values = np.array([calculate_alpha(t) for t in T_celsius])

# --- 创建高级可视化图形 ---
fig, axes = plt.subplots(3, 1, figsize=(8, 6), dpi=300, sharex=True)
plt.subplots_adjust(hspace=0.15) # 调整子图间距

# 定义通用绘图函数以保持风格一致
def plot_colored_line(ax, x, y, ylabel, title=None, y_limit=None):
    # 渐变色线条
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    
    # 颜色映射
    norm = plt.Normalize(x.min(), x.max())
    lc = LineCollection(segments, cmap='coolwarm', norm=norm)
    lc.set_array(x)
    lc.set_linewidth(2.5)
    ax.add_collection(lc)
    
    # 坐标轴设置
    ax.set_xlim(x.min(), x.max())
    if y_limit:
        ax.set_ylim(y_limit)
    else:
        # Auto scale with some padding
        margin = (y.max() - y.min()) * 0.1
        if margin == 0: margin = 0.1
        ax.set_ylim(y.min() - margin, y.max() + margin)

    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold', labelpad=10)
    if title:
        # ax.set_title(title, fontsize=14, pad=10, loc='left')
        # 将标题放在图内或者左上角作为标注
        ax.text(0.02, 0.9, title, transform=ax.transAxes, fontsize=12, fontweight='bold', 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # 网格与边框
    ax.grid(True, which="major", ls="-", alpha=0.3, color='#999999')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)


# --- 绘图 1: f_T(T) ---
plot_colored_line(axes[0], T_celsius, f_T, 
                 ylabel=r'$f_{T}(T)$', 
                 title=r'(a) Correction Factor $f_T$')

# f_T 特殊标注
axes[0].vlines(25, 0, 1.0, color='gray', linestyle=':', alpha=0.7)
axes[0].hlines(1.0, T_celsius.min(), 25, color='gray', linestyle=':', alpha=0.7)
axes[0].scatter([25], [1.0], color='black', zorder=10, s=20)
# Annotate cold region
t_cold = -20
val_cold = np.exp((Ea/R)*(1/(t_cold+273.15) - 1/T_ref))
axes[0].annotate('Cold Start:\nHigh Impedance', 
            xy=(t_cold, val_cold), xytext=(t_cold + 10, val_cold + 50),
            arrowprops=dict(arrowstyle='->', color='#2b6696', lw=1.5),
            fontsize=9)


# --- 绘图 2: P_leak(T) ---
plot_colored_line(axes[1], T_celsius, P_leak, 
                 ylabel=r'$P_{leak}$ (mW)', 
                 title=r'(b) Leakage Power $P_{leak}$')
# P_leak 特殊标注
p_at_25 = P0
axes[1].scatter([25], [p_at_25], color='black', zorder=10, s=20)
axes[1].text(27, p_at_25, r'$P_0=100$mW', verticalalignment='center')


# --- 绘图 3: alpha(T) ---
plot_colored_line(axes[2], T_celsius, alpha_values, 
                 ylabel=r'$\alpha(T)$', 
                 title=r'(c) Performance Factor $\alpha(T)$',
                 y_limit=(0.3, 1.1))

# alpha(T) 特殊标注
axes[2].vlines(T_start, 0, 1.0, color='gray', linestyle='--', alpha=0.5)
axes[2].vlines(T_crit, 0, 1.0, color='gray', linestyle='--', alpha=0.5)
axes[2].text(T_start - 2, 0.5, r'$T_{start}=40^{\circ}C$', rotation=90, verticalalignment='center', color='dimgray')
axes[2].text(T_crit + 2, 0.5, r'$T_{crit}=55^{\circ}C$', rotation=90, verticalalignment='center', color='dimgray')
axes[2].text(0, 1.02, 'Normal', fontsize=10, ha='center', color='green')
axes[2].text((T_start+T_crit)/2, 0.8, 'Throttling', fontsize=10, ha='center', rotation=-25, color='orange')
axes[2].text(T_crit + 10, 0.42, 'Protection', fontsize=10, ha='left', color='red')


# --- 公共 X 轴标签 ---
axes[2].set_xlabel('Operating Temperature $T$ ($^{\circ}$C)', fontsize=14, fontweight='bold', labelpad=10)

# 添加统一的颜色条
# Create a dummy ScalarMappable for the colorbar
norm = plt.Normalize(T_celsius.min(), T_celsius.max())
sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
sm.set_array([])

# Add colorbar to the right of the subplots
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7]) # [left, bottom, width, height]
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label('Temperature ($^{\circ}$C)', rotation=270, labelpad=15)
cbar.outline.set_visible(False)

# 保存
save_path = 'temper.png'
plt.savefig(save_path, bbox_inches='tight', dpi=300)
print(f"图片已保存至: {save_path}")
