import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

# --- 设置美赛 O 奖级绘图风格 ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['mathtext.fontset'] = 'stix'  # 公式字体风格
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

# --- 物理参数定义 ---
Ea = 40000  # 活化能 J/mol
R = 8.314   # 理想气体常数 J/(mol·K)
T_ref = 298.15  # 参考温度 25°C (K)

# 生成数据：范围 [-60, 60] 更符合电池实际极限工况
T_celsius = np.linspace(-60, 60, 1000)
T_curr = T_celsius + 273.15              
# f(T) 计算公式: Arrhenius 关系
f_T = np.exp((Ea / R) * (1 / T_curr - 1 / T_ref))

# --- 创建高级可视化图形 ---
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# 1. 创建渐变色线条 (Gradient Line)
# 将曲线分割成微小线段，根据温度值映射颜色
points = np.array([T_celsius, f_T]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)

# 自定义冷暖色图 (Cold Blue -> Optimal Green -> Hot Red)
# cooler colors for cold, warmer for hot
cmap_name = 'coolwarm' # 或者 'RdYlBu_r'
norm = plt.Normalize(T_celsius.min(), T_celsius.max())
lc = LineCollection(segments, cmap=cmap_name, norm=norm)
lc.set_array(T_celsius)
lc.set_linewidth(3.5) # 线条加粗，更有质感
ax.add_collection(lc)

# 2. 坐标轴与刻度设置
# ax.set_yscale('log') # Switch to linear scale
ax.set_xlim(T_celsius.min(), T_celsius.max())
ax.set_ylim(-100, f_T.max() * 1.05) 

# 3. 关键点标注 (Annotations)
# (1) 参考点 (25°C, 1.0)
ax.scatter([25], [1.0], color='black', zorder=10, s=50, edgecolor='white')
ax.vlines(25, 0, 1.0, color='gray', linestyle=':', alpha=0.7)
ax.hlines(1.0, T_celsius.min(), 25, color='gray', linestyle=':', alpha=0.7)
ax.text(26.5, 300, r'$T_{ref}=25^{\circ}C, f_T=1.0$ (Baseline)', fontsize=11, color='#333333', verticalalignment='bottom')

# (2) 低温区注释
t_cold = -20
val_cold = np.exp((Ea/R)*(1/(t_cold+273.15) - 1/T_ref))
ax.annotate('Cold Start Region:\nHigh Internal Impedance', 
            xy=(t_cold, val_cold), xytext=(t_cold + 10, 200),
            arrowprops=dict(arrowstyle='->', color='#2b6696', lw=1.5),
            fontsize=10, color='#053061', fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#2b6696", alpha=0.8))

# 4. 标签与标题 (LaTeX 格式)
ax.set_xlabel('Operating Temperature $T$ ($^{\circ}$C)', fontsize=14, fontweight='bold', labelpad=10)
ax.set_ylabel('Correction Factor $f_{T}(T)$', fontsize=14, fontweight='bold', labelpad=10)
ax.set_title('Arrhenius Dependence of Battery Parameters on Temperature', fontsize=16, pad=20, fontweight='bold')

# 5. 背景与装饰
ax.grid(True, which="major", ls="-", alpha=0.3, color='#999999')
ax.grid(True, which="minor", ls=":", alpha=0.15, color='#999999')
# 移除上方和右侧边框 (Tufte style)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# 加厚坐标轴
ax.spines['left'].set_linewidth(1.2)
ax.spines['bottom'].set_linewidth(1.2)

# 6. 添加颜色条
cbar = fig.colorbar(lc, ax=ax, pad=0.03)
cbar.set_label('Temperature Gradient ($^{\circ}$C)', rotation=270, labelpad=20, fontsize=12)
cbar.outline.set_visible(False) # 去掉颜色条边框

# 保存与显示
plt.tight_layout()
save_path = 'temperature_correction_factor_curve_O_award.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"美化后的图片已保存至: {save_path}")
plt.show()