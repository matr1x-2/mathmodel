import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 定义所有点的坐标
drop1 = np.array([17771.0343, 1.99857402, 1800.0])
boom1 = np.array([16703.65504395, 75.64558702, 1339.95305636])
drop2 = np.array([16330.72456494, 101.37703664, 1800.0])
boom2 = np.array([15987.48773543, 125.05968443, 1752.42789292])
drop3 = np.array([16361.88233474, 99.22721347, 1800.0])
boom3 = np.array([15314.09802611, 171.52221392, 1356.68910498])
M1 = np.array([20000, 0, 2000])
point_True = np.array([0, 200, 0])  # 标签为True的点
point_False = np.array([0, 0, 0])   # 标签为False的点

# 计算M1沿路径移动的点
D = np.linalg.norm(M1 - point_False)  # 总距离
T = D / 300  # 总时间

# 计算在时间t时的位置
def calculate_position(t):
    t_param = t / T
    return M1 + t_param * (point_False - M1)

M1_1 = calculate_position(9.95)
M1_2 = calculate_position(16.43)
M1_3 = calculate_position(22.57)

# 打印计算出的点坐标
print("M1_1:", M1_1)
print("M1_2:", M1_2)
print("M1_3:", M1_3)

# 创建3D图
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 绘制点并标注
points = {
    'drop1': drop1,
    'boom1': boom1,
    'drop2': drop2,
    'boom2': boom2,
    'drop3': drop3,
    'boom3': boom3,
    'M1': M1,
    'True': point_True,
    'False': point_False,
    'M1_1': M1_1,
    'M1_2': M1_2,
    'M1_3': M1_3
}

# 用不同颜色和标记区分点
colors = ['blue', 'cyan', 'blue', 'cyan', 'blue', 'cyan', 'red', 'green', 'black', 'orange', 'orange', 'orange']
markers = ['o', 'x', 'o', 'x', 'o', 'x', 's', '^', 'v', 'P', 'P', 'P']

for i, (label, point) in enumerate(points.items()):
    ax.scatter(*point, color=colors[i], marker=markers[i], s=100, label=label)
    ax.text(*point, label, fontsize=8)

# 连接M1和False的线段
ax.plot([M1[0], point_False[0]], [M1[1], point_False[1]], [M1[2], point_False[2]], color='gray', linestyle='--')

# 设置坐标轴标签
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')

# 设置图例
ax.legend()

# 保存图片为高分辨率PNG文件
plt.savefig('T3_draw.png', dpi=300, bbox_inches='tight')

# 显示图形
plt.show()