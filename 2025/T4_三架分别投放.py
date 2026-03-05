import numpy as np
import random
import csv
import os

# 参数定义
missile_pos = np.array([20000, 0, 2000])  # M1初始位置
missile_speed = 300
fake_target = np.array([0, 0, 0])
real_target_center = np.array([0, 200, 0])
real_target_radius = 7
real_target_height = 10

drone_pos_FY1 = np.array([17800, 0, 1800])  # FY1初始位置
drone_pos_FY2 = np.array([12000, 1400, 1400])  # FY2初始位置
drone_pos_FY3 = np.array([6000, -3000, 700])  # FY3初始位置
smoke_fall_speed = 3
smoke_effect_radius = 10
smoke_effect_duration = 20
g = 9.8

# 导弹速度向量计算
missile_dir = (fake_target - missile_pos) / np.linalg.norm(fake_target - missile_pos)
missile_velocity = missile_dir * missile_speed


# 采样圆柱表面点
def sample_cylinder(center, radius, height, num_points):
    theta = np.random.uniform(0, 2 * np.pi, num_points)
    z_choices = np.array([center[2], center[2] + height])
    z = np.random.choice(z_choices, size=num_points)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    return np.stack([x, y, z], axis=1)


# cylinder_points = sample_cylinder(real_target_center, real_target_radius, real_target_height, num_points=40)
cylinder_points = np.array([[0, 200, 5]])

# 判断有效遮蔽函数
def is_effectively_covered(missile_pos, smoke_center, points, threshold=0.90):
    PV = missile_pos - points
    TP = points - smoke_center
    PV_norm = np.linalg.norm(PV, axis=1)
    cross = np.linalg.norm(np.cross(TP, PV), axis=1)
    d = cross / PV_norm
    covered = d <= smoke_effect_radius
    return np.mean(covered) >= threshold


# 遮蔽时长计算函数（针对不同无人机位置）
def calculate_coverage_duration(drone_pos, theta, v, t_drop, t_delay):
    heading = np.array([-np.cos(theta), np.sin(theta), 0])
    drop_pos = drone_pos + heading * v * t_drop
    explode_pos = drop_pos + heading * v * t_delay
    explode_pos[2] = drop_pos[2] - 0.5 * g * t_delay ** 2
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
    times = np.arange(t_start, t_end, 0.05)
    covered_times = []
    start_time = None
    end_time = None

    for t in times:
        missile = get_missile_pos(t)
        smoke = get_smoke_center(t)
        if is_effectively_covered(missile, smoke, cylinder_points):
            covered_times.append(t)
            if start_time is None:
                start_time = t
            end_time = t

    if covered_times:
        duration = covered_times[-1] - covered_times[0]
        return duration, start_time, end_time, drop_pos, explode_pos
    else:
        return 0.0, None, None, drop_pos, explode_pos


def objective_FY1(x):
    theta, v, t_drop, t_delay = x
    duration, _, _, _, _ = calculate_coverage_duration(drone_pos_FY1, theta, v, t_drop, t_delay)
    return -duration


# 优化目标函数
def objective_FY2(x):
    theta, v, t_drop, t_delay = x
    duration, _, _, _, _ = calculate_coverage_duration(drone_pos_FY2, theta, v, t_drop, t_delay)
    return -duration


def objective_FY3(x):
    theta, v, t_drop, t_delay = x
    duration, _, _, _, _ = calculate_coverage_duration(drone_pos_FY3, theta, v, t_drop, t_delay)
    return -duration


# 遗传算法实现
def genetic_algorithm(objective_func, bounds, pop_size=50, generations=100, mutation_rate=0.15, crossover_rate=0.8):
    population = []
    for _ in range(pop_size):
        individual = [random.uniform(bounds[i][0], bounds[i][1]) for i in range(len(bounds))]
        population.append(individual)

    best_individual = None
    best_fitness = float('inf')

    for generation in range(generations):
        fitnesses = [objective_func(ind) for ind in population]
        current_best_idx = np.argmin(fitnesses)
        if fitnesses[current_best_idx] < best_fitness:
            best_fitness = fitnesses[current_best_idx]
            best_individual = population[current_best_idx].copy()

        max_fitness = max(fitnesses)
        normalized_fitnesses = [max_fitness - f for f in fitnesses]
        total_fitness = sum(normalized_fitnesses)
        if total_fitness == 0:
            probabilities = [1.0 / len(population)] * len(population)
        else:
            probabilities = [f / total_fitness for f in normalized_fitnesses]

        new_population = []
        new_population.append(best_individual)
        while len(new_population) < pop_size:
            parent1_idx = np.random.choice(len(population), p=probabilities)
            parent2_idx = np.random.choice(len(population), p=probabilities)
            parent1 = population[parent1_idx]
            parent2 = population[parent2_idx]
            if random.random() < crossover_rate:
                crossover_point = random.randint(1, len(bounds) - 1)
                child = parent1[:crossover_point] + parent2[crossover_point:]
            else:
                child = parent1 if random.random() < 0.5 else parent2
            for i in range(len(child)):
                if random.random() < mutation_rate:
                    child[i] = random.uniform(bounds[i][0], bounds[i][1])
            new_population.append(child)
        population = new_population

    return best_individual, best_fitness


# 优化区间
bounds = [(0, 2 * np.pi), (70, 140), (0, 30), (0, 20)]


def optimize_and_save_results(drone_name, drone_pos, objective_func, run_id, csv_writer):
    best_params, best_fitness = genetic_algorithm(objective_func, bounds)
    duration, start_time, end_time, drop_pos, explode_pos = calculate_coverage_duration(drone_pos, *best_params)
    theta, v, t_drop, t_delay = best_params

    csv_writer.writerow([
        drone_name,
        run_id,
        theta,
        v,
        t_drop,
        t_delay,
        duration,
        start_time if start_time is not None else "N/A",
        end_time if end_time is not None else "N/A",
        drop_pos[0], drop_pos[1], drop_pos[2],
        explode_pos[0], explode_pos[1], explode_pos[2]
    ])


# 创建并打开CSV文件
with open('optimization_results.csv', 'w', newline='') as csvfile:
    fieldnames = [
        'Drone', 'Run', 'Theta', 'V', 'T_drop', 'T_delay',
        'Duration', 'Start_time', 'End_time',
        'Drop_pos_x', 'Drop_pos_y', 'Drop_pos_z',
        'Explode_pos_x', 'Explode_pos_y', 'Explode_pos_z'
    ]
    writer = csv.writer(csvfile)
    writer.writerow(fieldnames)

    # 对每个无人机运行10次优化
    for run in range(1, 3):
        print(f"Running optimization for FY1, run {run}/2")
        optimize_and_save_results("FY1", drone_pos_FY1, objective_FY1, run, writer)

        print(f"Running optimization for FY2, run {run}/2")
        optimize_and_save_results("FY2", drone_pos_FY2, objective_FY2, run, writer)

        print(f"Running optimization for FY3, run {run}/2")
        optimize_and_save_results("FY3", drone_pos_FY3, objective_FY3, run, writer)

print("优化完成，结果已保存到 optimization_results.csv")