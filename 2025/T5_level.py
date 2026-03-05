import numpy as np
from scipy.optimize import differential_evolution

# 定义theta的遍历范围
theta_start = 7.8
theta_end = 8.3
theta_step = 0.1
theta_values = np.arange(theta_start, theta_end + theta_step, theta_step)

# 参数定义
missile_pos1 = np.array([20000, 0, 2000])  # M1初始位置
missile_pos2 = np.array([19000, 600, 2100])  # M2初始位置
missile_pos3 = np.array([18000, -600, 1900])  # M3初始位置

missile_speed = 300
fake_target = np.array([0, 0, 0])
real_target_center = np.array([0, 200, 0])
real_target_radius = 7
real_target_height = 10

# drone_pos = np.array([12000, 1400, 1400])  # FY1初始位置
# drone_pos = np.array([12000, 1400, 1400])  # FY2初始位置
drone_pos = np.array([6000, -3000, 700])  # FY3初始位置
# drone_pos = np.array([11000, 2000, 1800])  # FY4初始位置
# drone_pos = np.array([13000, -2000, 1300])  # FY5初始位置

smoke_fall_speed = 3
smoke_effect_radius = 10
smoke_effect_duration = 20
g = 9.8

# 导弹速度向量计算
missile_dir1 = (fake_target - missile_pos1) / np.linalg.norm(fake_target - missile_pos1)
missile_velocity1 = missile_dir1 * missile_speed
missile_dir2 = (fake_target - missile_pos2) / np.linalg.norm(fake_target - missile_pos2)
missile_velocity2 = missile_dir2 * missile_speed
missile_dir3 = (fake_target - missile_pos3) / np.linalg.norm(fake_target - missile_pos3)
missile_velocity3 = missile_dir3 * missile_speed


# 采样圆柱
def sample_cylinder(center, radius, height, num_points):
    theta = np.random.uniform(0, 2 * np.pi, num_points)
    z_choices = np.array([center[2], center[2] + height])
    z = np.random.choice(z_choices, size=num_points)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    return np.stack([x, y, z], axis=1)

# cylinder_points = sample_cylinder(real_target_center, real_target_radius, real_target_height, num_points=100)
cylinder_points = np.array([[0, 200, 5]])


# 判断有效遮蔽函数
def is_effectively_covered(missile_pos, smoke_center, points):
    PV = missile_pos - points
    TP = points - smoke_center
    PV_norm = np.linalg.norm(PV, axis=1)
    cross = np.linalg.norm(np.cross(TP, PV), axis=1)
    d = cross / PV_norm
    covered = d <= smoke_effect_radius
    # return np.mean(covered) >= threshold
    return covered


# 计算三枚弹的总遮蔽时长函数和每个烟雾弹对每个导弹的遮蔽时间
def calculate_total_coverage_duration(theta, v, t_drop1, t_delay1, t_drop2, t_delay2, t_drop3, t_delay3):

    heading = np.array([-np.cos(theta), np.sin(theta), 0])

    # 计算三枚弹的投放点和起爆点
    drop_pos1 = drone_pos + heading * v * t_drop1
    explode_pos1 = drop_pos1 + heading * v * t_delay1
    explode_pos1[2] = drop_pos1[2] - 0.5 * g * t_delay1 ** 2
    t_explode1 = t_drop1 + t_delay1

    drop_pos2 = drone_pos + heading * v * t_drop2
    explode_pos2 = drop_pos2 + heading * v * t_delay2
    explode_pos2[2] = drop_pos2[2] - 0.5 * g * t_delay2 ** 2
    t_explode2 = t_drop2 + t_delay2

    drop_pos3 = drone_pos + heading * v * t_drop3
    explode_pos3 = drop_pos3 + heading * v * t_delay3
    explode_pos3[2] = drop_pos3[2] - 0.5 * g * t_delay3 ** 2
    t_explode3 = t_drop3 + t_delay3

    # 确定时间范围
    t_min = min(t_explode1, t_explode2, t_explode3)
    t_max = max(t_explode1, t_explode2, t_explode3) + 20
    times = np.arange(t_min, t_max, 0.05)

    total_covered = 0
    # 初始化每个烟雾弹对每个导弹的遮蔽时间矩阵
    # 行: 烟雾弹 (1, 2, 3)
    # 列: 导弹 (M1, M2, M3)
    smoke_missile_coverage = np.zeros((3, 3))
    
    # 初始化每个烟雾弹对每个导弹的开始和结束时间矩阵
    # 行: 烟雾弹 (1, 2, 3)
    # 列: 导弹 (M1, M2, M3)
    # 每个元素是一个字典，包含 'start_time' 和 'end_time'
    smoke_missile_times = {}
    for i in range(3):
        for j in range(3):
            smoke_missile_times[(i, j)] = {'start_time': None, 'end_time': None}

    for t in times:
        missile1 = missile_pos1 + missile_velocity1 * t
        missile2 = missile_pos2 + missile_velocity2 * t
        missile3 = missile_pos3 + missile_velocity3 * t

        # 检查三枚弹中是否有任意一枚在此时间点提供遮蔽
        missile_covered = [False, False, False]  # 分别表示三枚导弹是否被遮蔽

        # 检查第一枚弹
        if t >= t_explode1 and t <= t_explode1 + 20:
            smoke_center = explode_pos1.copy()
            smoke_center[2] -= smoke_fall_speed * (t - t_explode1)

            # 检查每枚导弹是否被遮蔽
            m1_covered = is_effectively_covered(missile1, smoke_center, cylinder_points)
            m2_covered = is_effectively_covered(missile2, smoke_center, cylinder_points)
            m3_covered = is_effectively_covered(missile3, smoke_center, cylinder_points)

            if m1_covered:
                missile_covered[0] = True
                smoke_missile_coverage[0, 0] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(0, 0)]['start_time'] is None:
                    smoke_missile_times[(0, 0)]['start_time'] = t
                smoke_missile_times[(0, 0)]['end_time'] = t
            if m2_covered:
                missile_covered[1] = True
                smoke_missile_coverage[0, 1] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(0, 1)]['start_time'] is None:
                    smoke_missile_times[(0, 1)]['start_time'] = t
                smoke_missile_times[(0, 1)]['end_time'] = t
            if m3_covered:
                missile_covered[2] = True
                smoke_missile_coverage[0, 2] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(0, 2)]['start_time'] is None:
                    smoke_missile_times[(0, 2)]['start_time'] = t
                smoke_missile_times[(0, 2)]['end_time'] = t

        # 检查第二枚弹
        if t >= t_explode2 and t <= t_explode2 + 20:
            smoke_center = explode_pos2.copy()
            smoke_center[2] -= smoke_fall_speed * (t - t_explode2)

            # 检查每枚导弹是否被遮蔽
            m1_covered = is_effectively_covered(missile1, smoke_center, cylinder_points)
            m2_covered = is_effectively_covered(missile2, smoke_center, cylinder_points)
            m3_covered = is_effectively_covered(missile3, smoke_center, cylinder_points)

            if m1_covered:
                missile_covered[0] = True
                smoke_missile_coverage[1, 0] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(1, 0)]['start_time'] is None:
                    smoke_missile_times[(1, 0)]['start_time'] = t
                smoke_missile_times[(1, 0)]['end_time'] = t
            if m2_covered:
                missile_covered[1] = True
                smoke_missile_coverage[1, 1] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(1, 1)]['start_time'] is None:
                    smoke_missile_times[(1, 1)]['start_time'] = t
                smoke_missile_times[(1, 1)]['end_time'] = t
            if m3_covered:
                missile_covered[2] = True
                smoke_missile_coverage[1, 2] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(1, 2)]['start_time'] is None:
                    smoke_missile_times[(1, 2)]['start_time'] = t
                smoke_missile_times[(1, 2)]['end_time'] = t

        # 检查第三枚弹
        if t >= t_explode3 and t <= t_explode3 + 20:
            smoke_center = explode_pos3.copy()
            smoke_center[2] -= smoke_fall_speed * (t - t_explode3)

            # 检查每枚导弹是否被遮蔽
            m1_covered = is_effectively_covered(missile1, smoke_center, cylinder_points)
            m2_covered = is_effectively_covered(missile2, smoke_center, cylinder_points)
            m3_covered = is_effectively_covered(missile3, smoke_center, cylinder_points)

            if m1_covered:
                missile_covered[0] = True
                smoke_missile_coverage[2, 0] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(2, 0)]['start_time'] is None:
                    smoke_missile_times[(2, 0)]['start_time'] = t
                smoke_missile_times[(2, 0)]['end_time'] = t
            if m2_covered:
                missile_covered[1] = True
                smoke_missile_coverage[2, 1] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(2, 1)]['start_time'] is None:
                    smoke_missile_times[(2, 1)]['start_time'] = t
                smoke_missile_times[(2, 1)]['end_time'] = t
            if m3_covered:
                missile_covered[2] = True
                smoke_missile_coverage[2, 2] += 0.1
                # 记录开始和结束时间
                if smoke_missile_times[(2, 2)]['start_time'] is None:
                    smoke_missile_times[(2, 2)]['start_time'] = t
                smoke_missile_times[(2, 2)]['end_time'] = t

        # 计算当前时间点被遮蔽的导弹数量
        covered_missiles = sum(missile_covered)
        total_covered += 0.1 * covered_missiles  # 时间步长为0.1秒

    return total_covered, smoke_missile_coverage, smoke_missile_times


# 优化目标函数（修改为返回总遮蔽时长和覆盖矩阵）
def objective(params):
    global theta  # 确保可以访问全局theta变量
    v, t_drop1, t_delay1, t_drop2, t_delay2, t_drop3, t_delay3 = params
    total_coverage, coverage_matrix, coverage_times = calculate_total_coverage_duration(theta, v, t_drop1, t_delay1, t_drop2, t_delay2, t_drop3, t_delay3)  # 使用全局theta值
    # 将coverage_matrix和coverage_times存储为全局变量，避免重复计算
    global final_coverage_matrix, final_coverage_times
    final_coverage_matrix = coverage_matrix
    final_coverage_times = coverage_times
    return -total_coverage

# 初始化全局变量
final_coverage_matrix = None
final_coverage_times = None

bounds = [
    (70, 140),  # v: 飞行速度
    (0, 60),  # t_drop1: 第一枚弹投放时间
    (0, 20),  # t_delay1: 第一枚弹起爆延迟
    (0, 60),  # t_drop2: 第二枚弹投放时间
    (0, 20),  # t_delay2: 第二枚弹起爆延迟
    (0, 60),  # t_drop3: 第三枚弹投放时间
    (0, 20)  # t_delay3: 第三枚弹起爆延迟
]


# 存储所有theta值的结果
all_results = []
best_overall_result = None
best_overall_duration = -np.inf

print("开始遍历theta值进行优化...")
print(f"theta范围: {theta_start:.3f} 到 {theta_end:.3f} (步长: {theta_step:.3f})")
print(f"总共需要测试 {len(theta_values)} 个theta值\n")

# 遍历每个theta值
for i, current_theta in enumerate(theta_values):
    print(f"\n\n正在测试 theta = {current_theta:.3f} ({i+1}/{len(theta_values)})")
    
    # 设置全局theta值
    global theta
    theta = current_theta
    
    # 执行优化
    result = differential_evolution(objective, bounds, maxiter=40, popsize=15, tol=1e-6, disp=False)
    
    # 获取优化结果
    v_opt, t_drop1_opt, t_delay1_opt, t_drop2_opt, t_delay2_opt, t_drop3_opt, t_delay3_opt = result.x
    best_duration = -result.fun
    
    # 存储当前theta的结果
    current_result = {
        'theta': current_theta,
        'v_opt': v_opt,
        't_drop1_opt': t_drop1_opt,
        't_delay1_opt': t_delay1_opt,
        't_drop2_opt': t_drop2_opt,
        't_delay2_opt': t_delay2_opt,
        't_drop3_opt': t_drop3_opt,
        't_delay3_opt': t_delay3_opt,
        'best_duration': best_duration,
        'coverage_matrix': final_coverage_matrix.copy() if final_coverage_matrix is not None else None,
        'coverage_times': final_coverage_times.copy() if final_coverage_times is not None else None
    }
    all_results.append(current_result)
    
    if current_result['coverage_matrix'] is not None:
        print("\n此theta值下每个烟雾弹对每个导弹的遮蔽时间 (秒):")
        print("        导弹M1    导弹M2    导弹M3")
        for i in range(3):
            print(f"烟雾弹{i + 1}: {current_result['coverage_matrix'][i, 0]:8.2f} {current_result['coverage_matrix'][i, 1]:8.2f} {current_result['coverage_matrix'][i, 2]:8.2f}")
    
    if current_result['coverage_times'] is not None:
        print("此theta值下每个烟雾弹对每个导弹的开始和结束遮蔽时间:")
        print("烟雾弹-导弹组合    开始时间(s)    结束时间(s)")
        print("-" * 50)
        for i in range(3):
            for j in range(3):
                if current_result['coverage_matrix'][i, j] > 0:  # 只输出有遮蔽的组合
                    start_time = current_result['coverage_times'][(i, j)]['start_time']
                    end_time = current_result['coverage_times'][(i, j)]['end_time']
                    if start_time is not None and end_time is not None:
                        print(f"烟雾弹{i + 1} - 导弹M{j + 1}: {start_time:10.2f}    {end_time:10.2f}")
                    else:
                        print(f"烟雾弹{i + 1} - 导弹M{j + 1}: 无有效遮蔽")
    
    # 更新全局最优结果
    if best_duration > best_overall_duration:
        best_overall_duration = best_duration
        best_overall_result = current_result
    
    print(f"  此theta下的遮蔽时长: {best_duration:.2f} s")

print(f"\n遍历完成！全局最优结果:")
print(f"最优theta值: {best_overall_result['theta']:.3f}")
print(f"最优飞行速度v: {best_overall_result['v_opt']:.2f} m/s")


'''
print(f"第一枚弹最优投放时间: {best_overall_result['t_drop1_opt']:.2f} s")
print(f"第一枚弹最优起爆延迟: {best_overall_result['t_delay1_opt']:.2f} s")
print(f"第二枚弹最优投放时间: {best_overall_result['t_drop2_opt']:.2f} s")
print(f"第二枚弹最优起爆延迟: {best_overall_result['t_delay2_opt']:.2f} s")
print(f"第三枚弹最优投放时间: {best_overall_result['t_drop3_opt']:.2f} s")
print(f"第三枚弹最优起爆延迟: {best_overall_result['t_delay3_opt']:.2f} s")
print(f"最大总遮蔽时长: {best_overall_result['best_duration']:.2f} s")

# 计算最优theta值下的投放点和起爆点
theta = best_overall_result['theta']
heading_opt = np.array([-np.cos(theta), np.sin(theta), 0])
drop_pos1_opt = drone_pos + heading_opt * best_overall_result['v_opt'] * best_overall_result['t_drop1_opt']
explode_pos1_opt = drop_pos1_opt + heading_opt * best_overall_result['v_opt'] * best_overall_result['t_delay1_opt']
explode_pos1_opt[2] = drop_pos1_opt[2] - 0.5 * g * best_overall_result['t_delay1_opt'] ** 2

drop_pos2_opt = drone_pos + heading_opt * best_overall_result['v_opt'] * best_overall_result['t_drop2_opt']
explode_pos2_opt = drop_pos2_opt + heading_opt * best_overall_result['v_opt'] * best_overall_result['t_delay2_opt']
explode_pos2_opt[2] = drop_pos2_opt[2] - 0.5 * g * best_overall_result['t_delay2_opt'] ** 2

drop_pos3_opt = drone_pos + heading_opt * best_overall_result['v_opt'] * best_overall_result['t_drop3_opt']
explode_pos3_opt = drop_pos3_opt + heading_opt * best_overall_result['v_opt'] * best_overall_result['t_delay3_opt']
explode_pos3_opt[2] = drop_pos3_opt[2] - 0.5 * g * best_overall_result['t_delay3_opt'] ** 2

print(f"\n最优theta值下的投放和起爆点坐标:")
print(f"第一枚弹投放点坐标: {drop_pos1_opt}")
print(f"第一枚弹起爆点坐标: {explode_pos1_opt}")
print(f"第二枚弹投放点坐标: {drop_pos2_opt}")
print(f"第二枚弹起爆点坐标: {explode_pos2_opt}")
print(f"第三枚弹投放点坐标: {drop_pos3_opt}")
print(f"第三枚弹起爆点坐标: {explode_pos3_opt}")
'''