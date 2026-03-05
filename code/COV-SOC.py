# 导入必要的库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from matplotlib import rcParams


# --------------------------
# 1. 配置绘图参数（符合数模美赛O奖标准）
# --------------------------
def set_plot_style():
    """设置专业的绘图样式"""
    # 全局字体配置（确保英文显示清晰，避免乱码）
    rcParams['font.family'] = 'Arial'
    rcParams['font.size'] = 12
    rcParams['axes.titlesize'] = 16
    rcParams['axes.labelsize'] = 14
    rcParams['legend.fontsize'] = 12
    rcParams['xtick.labelsize'] = 11
    rcParams['ytick.labelsize'] = 11

    # 画布大小和分辨率（高分辨率适合论文/竞赛）
    plt.figure(figsize=(12, 8), dpi=300)

    # 去除顶部和右侧边框，保留专业感
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    # 添加网格（辅助读数，不干扰主数据）
    ax.grid(True, linestyle='--', alpha=0.7, color='#cccccc')


# --------------------------
# 2. 数据读取与清洗
# --------------------------
def load_and_clean_data(file_path):
    """
    读取数据集并进行清洗：
    1. 去除NaN值
    2. 3σ原则剔除异常值
    3. 按SOC分组取平均电压（减少噪声）
    """
    # 读取数据（根据实际文件编码调整，此处为utf-8）
    df = pd.read_csv(file_path, encoding='utf-8')

    # 确认SOC列和电压列（根据datasets.csv结构，SOC=列'25'，电压=列'3912'）
    soc_col = '25'
    voltage_col = '3912'

    # 步骤1：去除NaN值
    df_clean = df[[soc_col, voltage_col]].dropna()

    # 步骤2：3σ原则剔除异常值（避免极端值影响拟合）
    def remove_outliers(data, col):
        mean = data[col].mean()
        std = data[col].std()
        lower = mean - 3 * std
        upper = mean + 3 * std
        return data[(data[col] >= lower) & (data[col] <= upper)]

    df_clean = remove_outliers(df_clean, soc_col)
    df_clean = remove_outliers(df_clean, voltage_col)

    # 步骤3：按SOC分组取平均电压（降低数据噪声，使拟合更平滑）
    df_grouped = df_clean.groupby(soc_col, as_index=False)[voltage_col].mean()

    # 按SOC排序（确保拟合曲线顺序正确）
    df_grouped = df_grouped.sort_values(by=soc_col).reset_index(drop=True)

    # 转换为numpy数组（便于后续拟合计算）
    x_data = df_grouped[soc_col].values.astype(float)  # SOC数据
    y_data = df_grouped[voltage_col].values.astype(float)  # 电压数据

    return x_data, y_data


# --------------------------
# 3. 定义拟合函数（二/三/四次函数）
# --------------------------
def quad_func(x, a, b, c):
    """二次函数：y = a*x² + b*x + c"""
    return a * x ** 2 + b * x + c


def cubic_func(x, a, b, c, d):
    """三次函数：y = a*x³ + b*x² + c*x + d"""
    return a * x ** 3 + b * x ** 2 + c * x + d


def quartic_func(x, a, b, c, d, e):
    """四次函数：y = a*x⁴ + b*x³ + c*x² + d*x + e"""
    return a * x ** 4 + b * x ** 3 + c * x ** 2 + d * x + e


# --------------------------
# 4. 执行拟合并计算R²（拟合优度）
# --------------------------
def fit_and_evaluate(x, y, func):
    """
    执行曲线拟合并计算R²值：
    - 返回：拟合参数、R²值、拟合后的y值
    """
    # 曲线拟合（scipy.curve_fit）
    params, _ = curve_fit(func, x, y, maxfev=10000)  # 增加最大迭代次数确保收敛

    # 计算拟合值
    y_fit = func(x, *params)

    # 计算R²值（评估拟合效果，越接近1越好）
    ss_total = np.sum((y - np.mean(y)) ** 2)
    ss_residual = np.sum((y - y_fit) ** 2)
    r2 = 1 - (ss_residual / ss_total)

    return params, r2, y_fit


# --------------------------
# 5. 主函数（整合所有步骤）
# --------------------------
def main():
    # 数据文件路径（根据实际路径修改，此处为/mnt/datasets.csv）
    file_path = 'datasets.csv'

    # 步骤1：读取并清洗数据
    x_soc, y_voltage = load_and_clean_data(file_path)
    print(f"数据清洗完成：共{len(x_soc)}个有效数据点")

    # 步骤2：配置绘图样式
    set_plot_style()

    # 步骤3：执行三种函数拟合
    # 二次函数拟合
    quad_params, quad_r2, quad_y = fit_and_evaluate(x_soc, y_voltage, quad_func)
    # 三次函数拟合
    cubic_params, cubic_r2, cubic_y = fit_and_evaluate(x_soc, y_voltage, cubic_func)
    # 四次函数拟合
    quartic_params, quartic_r2, quartic_y = fit_and_evaluate(x_soc, y_voltage, quartic_func)

    # 步骤4：绘制图表（散点图+拟合曲线）
    # 绘制原始数据散点（半透明+白色边框，增强可读性）
    plt.scatter(x_soc, y_voltage, color='#1f77b4', s=60, alpha=0.7,
                edgecolors='white', linewidth=1.2, label='Original Data')

    # 绘制拟合曲线（不同颜色和线型区分）
    plt.plot(x_soc, quad_y, color='#d62728', linewidth=2.5, linestyle='-',
             label=f'Quadratic Fit (R²={quad_r2:.6f})')
    plt.plot(x_soc, cubic_y, color='#ff7f0e', linewidth=2.5, linestyle='--',
             label=f'Cubic Fit (R²={cubic_r2:.6f})')
    plt.plot(x_soc, quartic_y, color='#8c564b', linewidth=2.5, linestyle='-.',
             label=f'Quartic Fit (R²={quartic_r2:.6f})')

    # 设置坐标轴标签和标题（全部英文，符合要求）
    plt.xlabel('State of Charge (SOC, %)', labelpad=12)
    plt.ylabel('Power Supply Voltage (mV)', labelpad=12)
    plt.title('Relationship between SOC and Power Supply Voltage', pad=15)

    # 设置图例（位置在右上角，不遮挡数据）
    plt.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, framealpha=0.9)

    # 调整布局（避免标签被截断）
    plt.tight_layout()

    # 保存图片（路径为/mnt/COV-SOC.png，背景为白色）
    plt.savefig('/mnt/COV-SOC.png', dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print("图表已保存为：/mnt/COV-SOC.png")

    # 步骤5：打印拟合结果（输出完整方程）
    print("\n" + "=" * 60)
    print("拟合曲线方程（系数保留10位小数）")
    print("=" * 60)
    # 二次函数方程
    print(f"\n1. 二次函数：y = {quad_params[0]:.10f}x² + {quad_params[1]:.10f}x + {quad_params[2]:.10f}")
    print(f"   R²值：{quad_r2:.8f}")
    # 三次函数方程
    print(
        f"\n2. 三次函数：y = {cubic_params[0]:.10e}x³ + {cubic_params[1]:.10f}x² + {cubic_params[2]:.10f}x + {cubic_params[3]:.10f}")
    print(f"   R²值：{cubic_r2:.8f}")
    # 四次函数方程
    print(
        f"\n3. 四次函数：y = {quartic_params[0]:.10e}x⁴ + {quartic_params[1]:.10e}x³ + {quartic_params[2]:.10f}x² + {quartic_params[3]:.10f}x + {quartic_params[4]:.10f}")
    print(f"   R²值：{quartic_r2:.8f}")


# --------------------------
# 6. 运行主函数
# --------------------------
if __name__ == "__main__":
    # 安装依赖提示（若运行报错，先执行以下命令）
    # !pip install pandas numpy matplotlib scipy --upgrade
    main()