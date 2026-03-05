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
drone_heading = (fake_target - drone_pos) / np.linalg.norm(fake_target - drone_pos) # 无人机方向的单位向量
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
    heading = np.array([np.cos(theta), np.sin(theta), 0])
    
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
    v, t_drop, t_delay = x
    return -calculate_coverage_duration(15.6854236, v, t_drop, t_delay)

bounds = [(70, 140), (0, 15), (0, 15)]
result = differential_evolution(objective, bounds, maxiter=100, popsize=15, tol=1e-6, disp=True)

# 输出优化结果
v_opt, t_drop_opt, t_delay_opt = result.x
duration_opt = -result.fun

print(f"最优飞行速度v: {v_opt} m/s")
print(f"最优投放时间t_drop: {t_drop_opt} s")
print(f"最优起爆延迟t_delay: {t_delay_opt} s")
print(f"最大遮蔽时长: {duration_opt} s")

# 计算投放点和起爆点
heading_opt = np.array([np.cos(15.6854236), np.sin(15.6854236), 0])
drop_pos_opt = drone_pos + heading_opt * v_opt * t_drop_opt
explode_pos_opt = drop_pos_opt + heading_opt * v_opt * t_delay_opt
explode_pos_opt[2] = drop_pos_opt[2] - 0.5 * g * t_delay_opt**2
print(f"投放点坐标: {drop_pos_opt}")
print(f"起爆点坐标: {explode_pos_opt}")