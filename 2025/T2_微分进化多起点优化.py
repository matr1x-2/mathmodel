import numpy as np
from scipy.optimize import differential_evolution

# 参数定义
missile_pos = np.array([20000, 0, 2000])  # M1初始位置
missile_speed = 300
fake_target = np.array([0, 0, 0])
real_target_center = np.array([0, 200, 0])
real_target_radius = 7
real_target_height = 10

drone_pos = np.array([17800, 0, 1800])  # FY1初始位置
smoke_fall_speed = 3
smoke_effect_radius = 10
smoke_effect_duration = 20
g = 9.8

# 导弹速度向量计算
missile_dir = (fake_target - missile_pos) / np.linalg.norm(fake_target - missile_pos)
missile_velocity = missile_dir * missile_speed

# 采样圆柱表面点
def sample_cylinder(center, radius, height, num_points):
    theta = np.random.uniform(0, 2*np.pi, num_points)
    z_choices = np.array([center[2], center[2] + height])
    z = np.random.choice(z_choices, size=num_points)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    return np.stack([x, y, z], axis=1)

cylinder_points = sample_cylinder(real_target_center, real_target_radius, real_target_height, num_points=100)

# 判断有效遮蔽函数
def is_effectively_covered(missile_pos, smoke_center, points, threshold=0.95):
    PV = missile_pos - points
    TP = points - smoke_center
    PV_norm = np.linalg.norm(PV, axis=1)
    cross = np.linalg.norm(np.cross(TP, PV), axis=1)
    d = cross / PV_norm
    covered = d <= smoke_effect_radius
    return np.mean(covered) >= threshold

# 计算遮蔽时长函数
def calculate_coverage_duration(theta, v, t_drop, t_delay):
    heading = np.array([-np.cos(theta), np.sin(theta), 0])
    drop_pos = drone_pos + heading * v * t_drop
    explode_pos = drop_pos + heading * v * t_delay
    explode_pos[2] = drop_pos[2] - 0.5 * g * t_delay**2
    t_explode = t_drop + t_delay
    
    def get_missile_pos(t):
        return missile_pos + missile_velocity * t
        
    def get_smoke_center(t):
        pos = explode_pos.copy()
        if t >= t_explode:
            pos[2] -= smoke_fall_speed * (t - t_explode)
        return pos
        
    t_start = t_explode
    t_end = t_explode + 20
    times = np.arange(t_start, t_end, 0.05)
    covered_times = []
    
    for t in times:
        missile = get_missile_pos(t)
        smoke = get_smoke_center(t)
        if is_effectively_covered(missile, smoke, cylinder_points):
            covered_times.append(t)
            
    if covered_times:
        duration = covered_times[-1] - covered_times[0]
        return duration
    else:
        return 0.0

# 优化目标函数
def objective(x):
    theta, v, t_drop, t_delay = x
    return -calculate_coverage_duration(theta, v, t_drop, t_delay)

# 多起点优化策略
def multi_start_optimization():
    initial_points = [
        [0.0, 80, 0.5, 0.5],
        [1/180*np.pi, 90, 1, 1],
        [2/180*np.pi, 100, 10, 5],
        [3/180*np.pi, 110, 5, 2],
        [4/180*np.pi, 120, 2, 1],
        [5/180*np.pi, 80, 1, 1],
        [10/180*np.pi, 90, 1, 1],
        [15/180*np.pi, 100, 10, 5],
        [30/180*np.pi, 100, 0.5, 0.5]
    ]
    
    best_result = None
    best_value = float('inf')  # 因为是最小化负的遮蔽时长
    
    for i, point in enumerate(initial_points):
        print(f"正在优化起点 {i+1}/{len(initial_points)}: {point}")

        # 全局合法区间
        theta_min, theta_max = 0, 30 / 180 * np.pi
        v_min, v_max = 70, 140
        t_drop_min, t_drop_max = 0, 60
        t_delay_min, t_delay_max = 0, 20

        # 为每个起点定义局部搜索范围，并确保上下界合法
        bounds_local = [
            (max(theta_min, min(theta_max, point[0]-0.03)), min(theta_max, max(theta_min, point[0]+0.03))),
            (max(v_min, min(v_max, point[1]-30)), min(v_max, max(v_min, point[1]+30))),
            (max(t_drop_min, min(t_drop_max, point[2]-5)), min(t_drop_max, max(t_drop_min, point[2]+5))),
            (max(t_delay_min, min(t_delay_max, point[3]-3)), min(t_delay_max, max(t_delay_min, point[3]+3)))
        ]

        # 检查并修正上下界关系
        bounds_local = [(low, high) if low < high else (low, low+1e-3) for low, high in bounds_local]

        # 使用微分进化算法进行局部优化
        result_local = differential_evolution(objective, bounds_local, maxiter=50, popsize=10, tol=1e-6, disp=False)

        print(f"起点 {i+1} 优化结果: 遮蔽时长 = {-result_local.fun:.2f} s")

        # 更新最佳结果
        if result_local.fun < best_value:
            best_value = result_local.fun
            best_result = result_local
    
    return best_result

# 执行多起点优化
result = multi_start_optimization()

# 输出优化结果
if result is not None:
    theta_opt, v_opt, t_drop_opt, t_delay_opt = result.x
    duration_opt = -result.fun
    print(f"\n最优飞行方向θ: {theta_opt} rad")
    print(f"最优飞行速度v: {v_opt} m/s")
    print(f"最优投放时间t_drop: {t_drop_opt} s")
    print(f"最优起爆延迟t_delay: {t_delay_opt} s")
    print(f"最大遮蔽时长: {duration_opt} s")

    # 计算投放点和起爆点
    heading_opt = np.array([-np.cos(theta_opt), np.sin(theta_opt), 0])
    drop_pos_opt = drone_pos + heading_opt * v_opt * t_drop_opt
    explode_pos_opt = drop_pos_opt + heading_opt * v_opt * t_delay_opt
    explode_pos_opt[2] = drop_pos_opt[2] - 0.5 * g * t_delay_opt**2
    print(f"投放点坐标: {drop_pos_opt}")
    print(f"起爆点坐标: {explode_pos_opt}")
else:
    print("优化失败，未找到有效解")