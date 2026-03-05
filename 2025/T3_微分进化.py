import numpy as np
from scipy.optimize import differential_evolution
import pandas as pd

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

# 计算单枚烟幕弹的遮蔽时长
def calculate_single_coverage_duration(theta, v, t_drop, t_delay):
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
    t_end = t_explode + smoke_effect_duration
    times = np.arange(t_start, t_end, 0.1)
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

# 计算三枚烟幕弹的总遮蔽时长
def calculate_total_coverage_duration(theta, v, t_drop1, delta1, delta2, t_delay1, t_delay2, t_delay3):
    # 计算三枚弹的投放时间和起爆时间
    t_drop2 = t_drop1 + 1 + delta1
    t_drop3 = t_drop2 + 1 + delta2
    
    t_explode1 = t_drop1 + t_delay1
    t_explode2 = t_drop2 + t_delay2
    t_explode3 = t_drop3 + t_delay3
    
    # 无人机飞行方向
    heading = np.array([-np.cos(theta), np.sin(theta), 0])
    
    # 计算三枚弹的投放点和起爆点
    drop_pos1 = drone_pos + heading * v * t_drop1
    explode_pos1 = drop_pos1 + heading * v * t_delay1
    explode_pos1[2] = drop_pos1[2] - 0.5 * g * t_delay1**2
    
    drop_pos2 = drone_pos + heading * v * t_drop2
    explode_pos2 = drop_pos2 + heading * v * t_delay2
    explode_pos2[2] = drop_pos2[2] - 0.5 * g * t_delay2**2
    
    drop_pos3 = drone_pos + heading * v * t_drop3
    explode_pos3 = drop_pos3 + heading * v * t_delay3
    explode_pos3[2] = drop_pos3[2] - 0.5 * g * t_delay3**2
    
    # 导弹位置函数
    def get_missile_pos(t):
        return missile_pos + missile_velocity * t
    
    # 三枚烟幕弹的云团中心位置函数
    def get_smoke_center1(t):
        pos = explode_pos1.copy()
        if t >= t_explode1:
            pos[2] -= smoke_fall_speed * (t - t_explode1)
        return pos
        
    def get_smoke_center2(t):
        pos = explode_pos2.copy()
        if t >= t_explode2:
            pos[2] -= smoke_fall_speed * (t - t_explode2)
        return pos
        
    def get_smoke_center3(t):
        pos = explode_pos3.copy()
        if t >= t_explode3:
            pos[2] -= smoke_fall_speed * (t - t_explode3)
        return pos
    
    # 确定时间范围
    t_min = min(t_explode1, t_explode2, t_explode3)
    t_max = max(t_explode1, t_explode2, t_explode3) + smoke_effect_duration
    times = np.arange(t_min, t_max, 0.1)
    
    # 计算总遮蔽时间
    total_covered = 0
    for t in times:
        missile = get_missile_pos(t)
        smoke1 = get_smoke_center1(t)
        smoke2 = get_smoke_center2(t)
        smoke3 = get_smoke_center3(t)
        
        # 只要有一枚弹提供有效遮蔽就计数
        if (is_effectively_covered(missile, smoke1, cylinder_points) or
            is_effectively_covered(missile, smoke2, cylinder_points) or
            is_effectively_covered(missile, smoke3, cylinder_points)):
            total_covered += 0.1  # 时间步长为0.1秒
    
    return total_covered

# 优化目标函数
def objective(x):
    theta, v, t_drop1, delta1, delta2, t_delay1, t_delay2, t_delay3 = x
    return -calculate_total_coverage_duration(theta, v, t_drop1, delta1, delta2, t_delay1, t_delay2, t_delay3)

# 主优化函数
def optimize_three_smokes():
    # 定义变量边界
    bounds = [
        (0, 30 / 180 * np.pi),        # theta
        (70, 140),               # v
        (0, 15),                 # t_drop1
        (0, 15),                 # delta1
        (0, 15),                 # delta2
        (0, 15),                 # t_delay1
        (0, 15),                 # t_delay2
        (0, 15)                  # t_delay3
    ]
    
    # 使用微分进化算法进行优化
    result = differential_evolution(
        objective, 
        bounds, 
        strategy='best1bin',
        maxiter=200,           # 增加迭代次数
        popsize=30,            # 增加种群大小
        tol=1e-8,              # 减小容差
        mutation=(0.7, 1.2),   # 调整变异范围
        recombination=0.8,     # 增加重组概率
        disp=True,
        polish=True,
        updating='immediate',  # 立即更新
        workers=-1             # 使用所有可用的CPU核心
    )
    
    return result

# 执行优化
print("开始优化三枚烟幕弹的投放策略...")
result = optimize_three_smokes()

# 输出优化结果
if result.success:
    theta_opt, v_opt, t_drop1_opt, delta1_opt, delta2_opt, t_delay1_opt, t_delay2_opt, t_delay3_opt = result.x
    duration_opt = -result.fun
    
    # 计算三枚弹的具体参数
    t_drop2_opt = t_drop1_opt + 1 + delta1_opt
    t_drop3_opt = t_drop2_opt + 1 + delta2_opt
    
    t_explode1_opt = t_drop1_opt + t_delay1_opt
    t_explode2_opt = t_drop2_opt + t_delay2_opt
    t_explode3_opt = t_drop3_opt + t_delay3_opt
    
    heading_opt = np.array([-np.cos(theta_opt), np.sin(theta_opt), 0])
    
    drop_pos1_opt = drone_pos + heading_opt * v_opt * t_drop1_opt
    explode_pos1_opt = drop_pos1_opt + heading_opt * v_opt * t_delay1_opt
    explode_pos1_opt[2] = drop_pos1_opt[2] - 0.5 * g * t_delay1_opt**2
    
    drop_pos2_opt = drone_pos + heading_opt * v_opt * t_drop2_opt
    explode_pos2_opt = drop_pos2_opt + heading_opt * v_opt * t_delay2_opt
    explode_pos2_opt[2] = drop_pos2_opt[2] - 0.5 * g * t_delay2_opt**2
    
    drop_pos3_opt = drone_pos + heading_opt * v_opt * t_drop3_opt
    explode_pos3_opt = drop_pos3_opt + heading_opt * v_opt * t_delay3_opt
    explode_pos3_opt[2] = drop_pos3_opt[2] - 0.5 * g * t_delay3_opt**2
    
    # 计算每枚弹的单独遮蔽时长
    duration1 = calculate_single_coverage_duration(theta_opt, v_opt, t_drop1_opt, t_delay1_opt)
    duration2 = calculate_single_coverage_duration(theta_opt, v_opt, t_drop2_opt, t_delay2_opt)
    duration3 = calculate_single_coverage_duration(theta_opt, v_opt, t_drop3_opt, t_delay3_opt)
    
    # 将角度从弧度转换为度（0-360度，x轴正向为0，逆时针为正）
    angle_deg = np.degrees(theta_opt) % 360
    
    print("\n优化结果:")
    print(f"最优飞行方向: {angle_deg:.2f} 度")
    print(f"最优飞行速度: {v_opt:.2f} m/s")
    print(f"总遮蔽时长: {duration_opt:.2f} s")
    
    print("\n第一枚烟幕弹:")
    print(f"  投放时间: {t_drop1_opt:.2f} s")
    print(f"  起爆延迟: {t_delay1_opt:.2f} s")
    print(f"  投放点坐标: ({drop_pos1_opt[0]:.2f}, {drop_pos1_opt[1]:.2f}, {drop_pos1_opt[2]:.2f})")
    print(f"  起爆点坐标: ({explode_pos1_opt[0]:.2f}, {explode_pos1_opt[1]:.2f}, {explode_pos1_opt[2]:.2f})")
    print(f"  单独遮蔽时长: {duration1:.2f} s")
    
    print("\n第二枚烟幕弹:")
    print(f"  投放时间: {t_drop2_opt:.2f} s")
    print(f"  起爆延迟: {t_delay2_opt:.2f} s")
    print(f"  投放点坐标: ({drop_pos2_opt[0]:.2f}, {drop_pos2_opt[1]:.2f}, {drop_pos2_opt[2]:.2f})")
    print(f"  起爆点坐标: ({explode_pos2_opt[0]:.2f}, {explode_pos2_opt[1]:.2f}, {explode_pos2_opt[2]:.2f})")
    print(f"  单独遮蔽时长: {duration2:.2f} s")
    
    print("\n第三枚烟幕弹:")
    print(f"  投放时间: {t_drop3_opt:.2f} s")
    print(f"  起爆延迟: {t_delay3_opt:.2f} s")
    print(f"  投放点坐标: ({drop_pos3_opt[0]:.2f}, {drop_pos3_opt[1]:.2f}, {drop_pos3_opt[2]:.2f})")
    print(f"  起爆点坐标: ({explode_pos3_opt[0]:.2f}, {explode_pos3_opt[1]:.2f}, {explode_pos3_opt[2]:.2f})")
    print(f"  单独遮蔽时长: {duration3:.2f} s")
    
    # 保存结果到Excel文件（按照模板格式）
    data = {
        '无人机运动方向': [angle_deg, '', ''],
        '无人机运动速度 (m/s)': [v_opt, '', ''],
        '烟幕干扰弹编号': [1, 2, 3],
        '烟幕干扰弹投放点的x坐标 (m)': [drop_pos1_opt[0], drop_pos2_opt[0], drop_pos3_opt[0]],
        '烟幕干扰弹投放点的y坐标 (m)': [drop_pos1_opt[1], drop_pos2_opt[1], drop_pos3_opt[1]],
        '烟幕干扰弹投放点的z坐标 (m)': [drop_pos1_opt[2], drop_pos2_opt[2], drop_pos3_opt[2]],
        '烟幕干扰弹起爆点的x坐标 (m)': [explode_pos1_opt[0], explode_pos2_opt[0], explode_pos3_opt[0]],
        '烟幕干扰弹起爆点的y坐标 (m)': [explode_pos1_opt[1], explode_pos2_opt[1], explode_pos3_opt[1]],
        '烟幕干扰弹起爆点的z坐标 (m)': [explode_pos1_opt[2], explode_pos2_opt[2], explode_pos3_opt[2]],
        '有效干扰时长 (s)': [duration1, duration2, duration3]
    }
    
    df = pd.DataFrame(data)
    df.to_excel('result1_good.xlsx', index=False)
    print("\n结果已保存到 result1_good.xlsx")
    
else:
    print("优化失败:", result.message)