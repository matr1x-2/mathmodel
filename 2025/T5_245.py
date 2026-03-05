import numpy as np
import pandas as pd
import random

# 参数定义
missile_pos1 = np.array([20000, 0, 2000])  # M1初始位置
missile_pos2 = np.array([19000, 600, 2100])  # M2初始位置
missile_pos3 = np.array([18000, -600, 1900])  # M3初始位置

missile_speed = 300
fake_target = np.array([0, 0, 0])
real_target_center = np.array([0, 200, 0])
real_target_radius = 7
real_target_height = 10

drone_pos = np.array([17800, 0, 1800])  # FY1初始位置
# drone_pos = np.array([12000, 1400, 1400])  # FY2初始位置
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
    return covered


# 计算三枚弹的总遮蔽时长函数和每个烟雾弹对每个导弹的遮蔽时间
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
    times = np.arange(t_min, t_max, 0.05)

    total_covered = 0
    # 初始化每个烟雾弹对每个导弹的遮蔽时间矩阵
    # 行: 烟雾弹 (1, 2, 3)
    # 列: 导弹 (M1, M2, M3)
    smoke_missile_coverage = np.zeros((3, 3))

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
            if m2_covered:
                missile_covered[1] = True
                smoke_missile_coverage[0, 1] += 0.1
            if m3_covered:
                missile_covered[2] = True
                smoke_missile_coverage[0, 2] += 0.1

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
            if m2_covered:
                missile_covered[1] = True
                smoke_missile_coverage[1, 1] += 0.1
            if m3_covered:
                missile_covered[2] = True
                smoke_missile_coverage[1, 2] += 0.1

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
            if m2_covered:
                missile_covered[1] = True
                smoke_missile_coverage[2, 1] += 0.1
            if m3_covered:
                missile_covered[2] = True
                smoke_missile_coverage[2, 2] += 0.1

        # 计算当前时间点被遮蔽的导弹数量
        covered_missiles = sum(missile_covered)
        total_covered += 0.1 * covered_missiles  # 时间步长为0.1秒

    return total_covered, smoke_missile_coverage


# 优化目标函数（修改为返回总遮蔽时长和覆盖矩阵）
def evaluate_individual(params):
    total_coverage, coverage_matrix = calculate_total_coverage_duration(params)
    return total_coverage, coverage_matrix


# 遗传算法实现（修改为记录覆盖矩阵）
def genetic_algorithm(evaluate_func, bounds, pop_size=50, generations=100, mutation_rate=0.1, crossover_rate=0.8):
    # 初始化种群
    population = []
    for _ in range(pop_size):
        individual = [random.uniform(bounds[i][0], bounds[i][1]) for i in range(len(bounds))]
        # 确保投放时间间隔大于1秒
        while True:
            t1, t2, t3 = individual[2], individual[4], individual[6]
            if abs(t1 - t2) >= 1 and abs(t1 - t3) >= 1 and abs(t2 - t3) >= 1:
                break
            # 如果不满足条件，重新生成投放时间
            individual[2] = random.uniform(bounds[2][0], bounds[2][1])
            individual[4] = random.uniform(bounds[4][0], bounds[4][1])
            individual[6] = random.uniform(bounds[6][0], bounds[6][1])
        population.append(individual)

    best_individual = None
    best_fitness = float('inf')
    best_coverage_matrix = None  # 新增：保存最佳覆盖矩阵

    for generation in range(generations):
        # 评估适应度
        fitnesses = []
        coverage_matrices = []  # 新增：保存每个个体的覆盖矩阵

        for ind in population:
            total_coverage, coverage_matrix = evaluate_func(ind)
            fitnesses.append(-total_coverage)  # 使用负值作为适应度
            coverage_matrices.append(coverage_matrix)  # 保存覆盖矩阵

        # 更新最佳个体
        current_best_idx = np.argmin(fitnesses)
        if fitnesses[current_best_idx] < best_fitness:
            best_fitness = fitnesses[current_best_idx]
            best_individual = population[current_best_idx].copy()
            best_coverage_matrix = coverage_matrices[current_best_idx].copy()  # 保存最佳覆盖矩阵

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

            # 确保投放时间间隔大于1秒
            while True:
                t1, t2, t3 = child[2], child[4], child[6]
                if abs(t1 - t2) >= 1 and abs(t1 - t3) >= 1 and abs(t2 - t3) >= 1:
                    break
                # 如果不满足条件，重新生成投放时间
                if abs(t1 - t2) < 1:
                    if random.random() < 0.5:
                        child[2] = t2 + 1 if t1 < t2 else t2 - 1
                    else:
                        child[4] = t1 + 1 if t2 < t1 else t1 - 1
                if abs(t1 - t3) < 1:
                    if random.random() < 0.5:
                        child[2] = t3 + 1 if t1 < t3 else t3 - 1
                    else:
                        child[6] = t1 + 1 if t3 < t1 else t1 - 1
                if abs(t2 - t3) < 1:
                    if random.random() < 0.5:
                        child[4] = t3 + 1 if t2 < t3 else t3 - 1
                    else:
                        child[6] = t2 + 1 if t3 < t2 else t2 - 1

                # 确保时间在边界内
                child[2] = max(bounds[2][0], min(bounds[2][1], child[2]))
                child[4] = max(bounds[4][0], min(bounds[4][1], child[4]))
                child[6] = max(bounds[6][0], min(bounds[6][1], child[6]))

            new_population.append(child)

        population = new_population

    return best_individual, -best_fitness, best_coverage_matrix  # 修改返回值为最佳个体、最佳适应度和最佳覆盖矩阵


# 定义参数边界
bounds = [
    (0, 2 * np.pi),  # theta: 飞行方向
    (70, 140),  # v: 飞行速度
    (0, 60),  # t_drop1: 第一枚弹投放时间
    (0, 20),  # t_delay1: 第一枚弹起爆延迟
    (0, 60),  # t_drop2: 第二枚弹投放时间
    (0, 20),  # t_delay2: 第二枚弹起爆延迟
    (0, 60),  # t_drop3: 第三枚弹投放时间
    (0, 20)  # t_delay3: 第三枚弹起爆延迟
]

# 执行优化
print("使用遗传算法优化三枚烟幕干扰弹的投放策略...")
best_params, best_duration, coverage_matrix = genetic_algorithm(evaluate_individual, bounds, pop_size=50,
                                                                generations=100)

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

# 打印每个烟雾弹对每个导弹的遮蔽时间
print("\n每个烟雾弹对每个导弹的遮蔽时间 (秒):")
print("        导弹M1    导弹M2    导弹M3")
for i in range(3):
    print(f"烟雾弹{i + 1}: {coverage_matrix[i, 0]:8.2f} {coverage_matrix[i, 1]:8.2f} {coverage_matrix[i, 2]:8.2f}")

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