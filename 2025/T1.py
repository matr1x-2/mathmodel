import numpy as np

# 参数定义
missile_pos = np.array([20000, 0, 2000])  # M1初始位置
missile_speed = 300
fake_target = np.array([0, 0, 0])
real_target_center = np.array([0, 200, 0])
real_target_radius = 7
real_target_height = 10

drone_pos = np.array([17800, 0, 1800])  # FY1初始位置
drone_speed = 120
drone_heading = np.array([-1, 0, 0])  # 无人机方向的单位向量
smoke_drop_time = 1.5
smoke_explode_delay = 3.6
smoke_explode_time = smoke_drop_time + smoke_explode_delay
smoke_fall_speed = 3
smoke_effect_radius = 10
smoke_effect_duration = 20
g = 9.8

def sample_cylinder(center, radius, height, num_points):
    theta = np.random.uniform(0, 2*np.pi, num_points)
    z_choices = np.array([center[2], center[2] + height])
    z = np.random.choice(z_choices, size=num_points)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    return np.stack([x, y, z], axis=1)

cylinder_points = sample_cylinder(real_target_center, real_target_radius, real_target_height, num_points=1000)

# 计算烟幕弹投放点
smoke_drop_pos = drone_pos + drone_heading * drone_speed * smoke_drop_time

# 计算烟幕弹起爆点
def get_smoke_explode_pos(drop_pos, heading, speed, dt):
    # 水平分量
    pos = drop_pos + heading * speed * dt
    # 垂直分量
    pos[2] = drop_pos[2] - 0.5 * g * dt**2
    return pos

smoke_explode_pos = get_smoke_explode_pos(smoke_drop_pos, drone_heading, drone_speed, smoke_explode_delay)

# 时间步进
t_start = smoke_explode_time
t_end = t_start + smoke_effect_duration
times = np.arange(t_start, t_end, 0.005)

def get_missile_pos(t):
    direction = (fake_target - missile_pos) / np.linalg.norm(fake_target - missile_pos)
    return missile_pos + direction * missile_speed * t

def get_smoke_center(t):
    # 烟幕云团以3m/s下沉
    pos = smoke_explode_pos.copy()
    pos[2] -= smoke_fall_speed * (t - smoke_explode_time)
    return pos

def is_effectively_covered(missile_pos, smoke_center, points, threshold=0.99):
    PV = missile_pos - points
    TP = points - smoke_center
    PV_norm = np.linalg.norm(PV, axis=1)
    cross = np.linalg.norm(np.cross(TP, PV), axis=1)
    d = cross / PV_norm
    covered = d <= smoke_effect_radius
    return np.mean(covered) >= threshold, d

# 计算导弹与烟幕云团到目标的距离
def missile_to_target_dist(t):
    missile = get_missile_pos(t)
    return np.linalg.norm(missile - real_target_center)

def smoke_to_target_dist(t):
    smoke = get_smoke_center(t)
    return np.linalg.norm(smoke - real_target_center)

# 搜索有效遮蔽时长
covered_times = []
for t in times:
    missile = get_missile_pos(t)
    smoke = get_smoke_center(t)
    missile_dist = missile_to_target_dist(t)
    smoke_dist = smoke_to_target_dist(t)
    covered, d_arr = is_effectively_covered(missile, smoke, cylinder_points)
    d_val = np.mean(d_arr)

    left_arg = smoke_dist**2 - d_val**2
    right_arg = 10**2 - d_val**2
    left = np.sqrt(left_arg) if left_arg >= 0 else 0
    right = np.sqrt(right_arg) if right_arg >= 0 else 0

    if missile_dist <= (left - right):
        print(missile_dist)
        print(smoke_dist)
        print(t)
        break

    if covered:
        covered_times.append(t)

if covered_times:
    duration = covered_times[-1] - covered_times[0]
    print(f"烟幕干扰弹对M1的有效遮蔽时长为: {duration:.2f} 秒")
else:
    print("没有有效遮蔽时间段。")