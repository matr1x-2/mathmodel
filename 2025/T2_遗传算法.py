import numpy as np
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

# 使用遗传算法的简单实现
def genetic_algorithm(objective_func, bounds, pop_size=100, generations=500, mutation_rate=0.15, crossover_rate=0.8):
    # 初始化种群
    population = []
    for _ in range(pop_size):
        individual = [random.uniform(bounds[i][0], bounds[i][1]) for i in range(len(bounds))]
        population.append(individual)
    
    best_individual = None
    best_fitness = float('inf')
    
    for generation in range(generations):
        # 评估适应度
        fitnesses = [objective_func(ind) for ind in population]
        
        # 更新最佳个体
        current_best_idx = np.argmin(fitnesses)
        if fitnesses[current_best_idx] < best_fitness:
            best_fitness = fitnesses[current_best_idx]
            best_individual = population[current_best_idx].copy()
        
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
    
    return best_individual, best_fitness

def multi_algorithm_optimization():
    bounds = [(0, 2*np.pi), (70, 140), (0, 60), (0, 20)]

    print("使用遗传算法进行优化...")
    ga_result, ga_fitness = genetic_algorithm(objective, bounds, pop_size=50, generations=100)
    ga_duration = -ga_fitness
    print(f"遗传算法结果: 遮蔽时长 = {ga_duration:.2f} s")

    print(f"\n遮蔽时长: {ga_duration:.2f} s")
    
    return ga_result, ga_duration

# 执行优化
best_params, best_duration = multi_algorithm_optimization()

# 输出优化结果
theta_opt, v_opt, t_drop_opt, t_delay_opt = best_params
print(f"\n最优飞行方向θ: {theta_opt} rad")
print(f"最优飞行速度v: {v_opt} m/s")
print(f"最优投放时间t_drop: {t_drop_opt} s")
print(f"最优起爆延迟t_delay: {t_delay_opt} s")
print(f"最大遮蔽时长: {best_duration} s")

# 计算投放点和起爆点
heading_opt = np.array([-np.cos(theta_opt), np.sin(theta_opt), 0])
drop_pos_opt = drone_pos + heading_opt * v_opt * t_drop_opt
explode_pos_opt = drop_pos_opt + heading_opt * v_opt * t_delay_opt
explode_pos_opt[2] = drop_pos_opt[2] - 0.5 * g * t_delay_opt**2
print(f"投放点坐标: {drop_pos_opt}")
print(f"起爆点坐标: {explode_pos_opt}")