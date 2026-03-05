import matplotlib.pyplot as plt

# 数据点
theta_points = [140, 150, 160, 170, 176, 180, 190, 200, 210, 230]
T_max_points = [4.6, 5.3, 5.7, 6.0, 6.6, 5.4, 4.4, 4.3, 4.0, 0.0]

# 创建图形和坐标轴
plt.figure(figsize=(10, 6))
plt.plot(theta_points, T_max_points, linestyle='-', linewidth=2, color='blue')

# 添加标题和标签
plt.title('T_max as a Function of θ', fontsize=14)
plt.xlabel('θ (degrees)', fontsize=12)
plt.ylabel('T_max', fontsize=12)

# 设置网格
plt.grid(True, linestyle='--', alpha=0.7)

# 调整坐标轴范围以更好地显示数据
plt.xlim(130, 240)
plt.ylim(-0.5, 7.0)

# 显示图形
plt.tight_layout()
plt.show()