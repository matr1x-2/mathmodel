import numpy as np
import pandas as pd
import random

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
def is_effectively_covered(missile_pos, smoke_center, points, threshold=0.95):
    PV = missile_pos - points
    TP = points - smoke_center
    PV_norm = np.linalg.norm(PV, axis=1)
    cross = np.linalg.norm(np.cross(TP, PV), axis=1)
    d = cross / PV_norm
    covered = d <= smoke_effect_radius
    return np.mean(covered) >= threshold

# 计算三枚弹的总遮蔽时长函数
def calculate_total_coverage_duration(params):
    # 解析参数
    theta, v, t_drop1, t_delay1, t_drop2, t_delay2, t_drop3, t_delay3 = params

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
    times = np.arange(t_min, t_max, 0.1)

    total_covered = 0
    total_covered1 = 0
    total_covered2 = 0
    total_covered3 = 0

    for t in times:
        missile = missile_pos + missile_velocity * t

        # 检查三枚弹中是否有任意一枚在此时间点提供遮蔽
        covered = False
        every_covered = [False, False, False]  # 分别记录每枚弹的遮蔽状态

        # 检查第一枚弹
        if t >= t_explode1 and t <= t_explode1 + 20:
            smoke_center = explode_pos1.copy()
            smoke_center[2] -= smoke_fall_speed * (t - t_explode1)
            if is_effectively_covered(missile, smoke_center, cylinder_points):
                covered = True
                every_covered[0] = True

        # 检查第二枚弹
        if not covered and t >= t_explode2 and t <= t_explode2 + 20:
            smoke_center = explode_pos2.copy()
            smoke_center[2] -= smoke_fall_speed * (t - t_explode2)
            if is_effectively_covered(missile, smoke_center, cylinder_points):
                covered = True
                every_covered[1] = True

        # 检查第三枚弹
        if not covered and t >= t_explode3 and t <= t_explode3 + 20:
            smoke_center = explode_pos3.copy()
            smoke_center[2] -= smoke_fall_speed * (t - t_explode3)
            if is_effectively_covered(missile, smoke_center, cylinder_points):
                covered = True
                every_covered[2] = True

        if covered:
            total_covered += 0.1  # 时间步长为0.1秒
        if every_covered[0]:
            total_covered1 += 0.1
        if every_covered[1]:
            total_covered2 += 0.1
        if every_covered[2]:
            total_covered3 += 0.1

    return total_covered, total_covered1, total_covered2, total_covered3


# 遗传算法实现
def genetic_algorithm(objective_func, bounds, pop_size=100, generations=200, mutation_rate=0.15, crossover_rate=0.8):
    # 初始化种群
    population = []
    for _ in range(pop_size):
        individual = [random.uniform(bounds[i][0], bounds[i][1]) for i in range(len(bounds))]
        population.append(individual)

    best_individual = None
    best_fitness = float('inf')
    best_durations = None  # 存储最佳个体的各弹遮蔽时长

    for generation in range(generations):
        # 评估适应度
        fitnesses = []
        durations_list = []  # 存储每个个体的各弹遮蔽时长

        for ind in population:
            total_duration, duration1, duration2, duration3 = calculate_total_coverage_duration(ind)
            fitness = -total_duration
            fitnesses.append(fitness)
            durations_list.append((duration1, duration2, duration3))

        # 更新最佳个体
        current_best_idx = np.argmin(fitnesses)
        if fitnesses[current_best_idx] < best_fitness:
            best_fitness = fitnesses[current_best_idx]
            best_individual = population[current_best_idx].copy()
            best_durations = durations_list[current_best_idx]  # 存储最佳个体的各弹遮蔽时长

        # 选择（轮盘赌选择）
        max_fitness = max(fitnesses)
        normalized_fitnesses = [max_fitness - f for f in fitnesses]
        total_fitness = sum(normalized_fitnesses)
        if total_fitness == 0:
            probabilities = [1.0 / len(population)] * len(population)
        else:
            probabilities = [f / total_fitness for f in normalized_fitnesses]

        # 创建新一代种群
        new_population = []

        # 保留最佳个体（精英保留）
        new_population.append(best_individual)

        # 生成新一代
        while len(new_population) < pop_size:
            # 选择父代
            parent1_idx = np.random.choice(len(population), p=probabilities)
            parent2_idx = np.random.choice(len(population), p=probabilities)

            parent1 = population[parent1_idx]
            parent2 = population[parent2_idx]

            # 交叉
            if random.random() < crossover_rate:
                crossover_point = random.randint(1, len(bounds) - 1)
                child = parent1[:crossover_point] + parent2[crossover_point:]
            else:
                child = parent1 if random.random() < 0.5 else parent2

            # 变异
            for i in range(len(child)):
                if random.random() < mutation_rate:
                    child[i] = random.uniform(bounds[i][0], bounds[i][1])

            new_population.append(child)

        population = new_population

    return best_individual, best_fitness, best_durations


# 定义参数边界
bounds = [
    (0, 0.3),  # theta: 飞行方向
    (100, 140),  # v: 飞行速度
    (0, 15),  # t_drop1: 第一枚弹投放时间
    (0, 15),  # t_delay1: 第一枚弹起爆延迟
    (0, 15),  # t_drop2: 第二枚弹投放时间
    (0, 15),  # t_delay2: 第二枚弹起爆延迟
    (0, 30),  # t_drop3: 第三枚弹投放时间
    (0, 20)  # t_delay3: 第三枚弹起爆延迟
]

# 执行优化
print("使用遗传算法优化三枚烟幕干扰弹的投放策略...")
best_params, best_fitness, best_durations = genetic_algorithm(None, bounds, pop_size=50, generations=100)
best_duration = -best_fitness
duration1, duration2, duration3 = best_durations

# 输出优化结果
theta_opt, v_opt, t_drop1_opt, t_delay1_opt, t_drop2_opt, t_delay2_opt, t_drop3_opt, t_delay3_opt = best_params
print(f"\n最优飞行方向θ: {theta_opt} rad")
print(f"最优飞行速度v: {v_opt} m/s")
print(f"第一枚弹最优投放时间: {t_drop1_opt} s")
print(f"第一枚弹最优起爆延迟: {t_delay1_opt} s")
print(f"第二枚弹最优投放时间: {t_drop2_opt} s")
print(f"第二枚弹最优起爆延迟: {t_delay2_opt} s")
print(f"第三枚弹最优投放时间: {t_drop3_opt} s")
print(f"第三枚弹最优起爆延迟: {t_delay3_opt} s")
print(f"最大总遮蔽时长: {best_duration} s")

# 计算投放点和起爆点
heading_opt = np.array([-np.cos(theta_opt), np.sin(theta_opt), 0])
drop_pos1_opt = drone_pos + heading_opt * v_opt * t_drop1_opt
explode_pos1_opt = drop_pos1_opt + heading_opt * v_opt * t_delay1_opt
explode_pos1_opt[2] = drop_pos1_opt[2] - 0.5 * g * t_delay1_opt ** 2

drop_pos2_opt = drone_pos + heading_opt * v_opt * t_drop2_opt
explode_pos2_opt = drop_pos2_opt + heading_opt * v_opt * t_delay2_opt
explode_pos2_opt[2] = drop_pos2_opt[2] - 0.5 * g * t_delay2_opt ** 2

drop_pos3_opt = drone_pos + heading_opt * v_opt * t_drop3_opt
explode_pos3_opt = drop_pos3_opt + heading_opt * v_opt * t_delay3_opt
explode_pos3_opt[2] = drop_pos3_opt[2] - 0.5 * g * t_delay3_opt ** 2

print(f"\n第一枚弹投放点坐标: {drop_pos1_opt}")
print(f"第一枚弹起爆点坐标: {explode_pos1_opt}")
print(f"第二枚弹投放点坐标: {drop_pos2_opt}")
print(f"第二枚弹起爆点坐标: {explode_pos2_opt}")
print(f"第三枚弹投放点坐标: {drop_pos3_opt}")
print(f"第三枚弹起爆点坐标: {explode_pos3_opt}")

print(f"\n第一枚弹有效遮蔽时长: {duration1} s")
print(f"第二枚弹有效遮蔽时长: {duration2} s")
print(f"第三枚弹有效遮蔽时长: {duration3} s")
print(f"总有效遮蔽时长: {best_duration} s")

# 保存结果到Excel文件
result_df = pd.DataFrame({
    '无人机运动方向': [np.pi-theta_opt] * 3,  # 每枚弹都一样
    '无人机运动速度 (m/s)': [v_opt] * 3,  # 每枚弹都一样
    '烟幕干扰弹编号': [1, 2, 3],
    '烟幕干扰弹投放点的x坐标 (m)': [drop_pos1_opt[0], drop_pos2_opt[0], drop_pos3_opt[0]],
    '烟幕干扰弹投放点的y坐标 (m)': [drop_pos1_opt[1], drop_pos2_opt[1], drop_pos3_opt[1]],
    '烟幕干扰弹投放点的z坐标 (m)': [drop_pos1_opt[2], drop_pos2_opt[2], drop_pos3_opt[2]],
    '烟幕干扰弹起爆点的x坐标 (m)': [explode_pos1_opt[0], explode_pos2_opt[0], explode_pos3_opt[0]],
    '烟幕干扰弹起爆点的y坐标 (m)': [explode_pos1_opt[1], explode_pos2_opt[1], explode_pos3_opt[1]],
    '烟幕干扰弹起爆点的z坐标 (m)': [explode_pos1_opt[2], explode_pos2_opt[2], explode_pos3_opt[2]],
    '有效干扰时长 (s)': [duration1, duration2, duration3]  # 添加每枚弹的有效遮蔽时长
})

# 保存到Excel文件
with pd.ExcelWriter('result1 .xlsx', engine='openpyxl') as writer:
    result_df.to_excel(writer, sheet_name='Sheet1', index=False)

    # 获取工作表
    worksheet = writer.sheets['Sheet1']

    # 添加注释行
    worksheet.cell(row=6, column=1, value="注：以x轴为正向，逆时针方向为正，取值0~360（度）。")

print("\n结果已保存到result1.xlsx")