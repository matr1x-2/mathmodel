import numpy as np
import random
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

# 计算遮蔽时长函数（统计所有遮蔽区间总时长）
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
    in_cover = False
    cover_start = None
    periods = []
    for t in times:
        missile = get_missile_pos(t)
        smoke = get_smoke_center(t)
        if is_effectively_covered(missile, smoke, cylinder_points):
            if not in_cover:
                cover_start = t
                in_cover = True
        else:
            if in_cover:
                periods.append((float(cover_start), float(t)))
                in_cover = False
    if in_cover:
        periods.append((float(cover_start), float(times[-1])))
    # 合并区间并统计总时长
    total, _ = merge_coverage_periods([periods])
    return total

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

# 合并多个遮蔽时间段，计算总有效遮蔽时长
def merge_coverage_periods(periods):
    # 过滤掉None和空period
    valid_periods = [p for p in periods if p and len(p) > 0]
    if not valid_periods:
        return 0.0, []
    # 展开所有区间
    all_periods = [item for sublist in valid_periods for item in sublist]
    all_periods = sorted(all_periods, key=lambda x: x[0])
    merged = []
    for start, end in all_periods:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    total = sum(end - start for start, end in merged)
    # 转为tuple
    merged = [tuple(x) for x in merged]
    return total, merged

# 计算每枚弹的遮蔽时间段
def get_coverage_period(theta, v, t_drop, t_delay):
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
    in_cover = False
    cover_start = None
    periods = []
    for t in times:
        missile = get_missile_pos(t)
        smoke = get_smoke_center(t)
        if is_effectively_covered(missile, smoke, cylinder_points):
            if not in_cover:
                cover_start = t
                in_cover = True
        else:
            if in_cover:
                periods.append((float(cover_start), float(t)))
                in_cover = False
    if in_cover:
        periods.append((float(cover_start), float(times[-1])))
    return periods  # 返回所有连续遮蔽区间

def solve_problem3():
    bounds = [(0, 30/180*np.pi), (70, 140), (0, 15), (0, 15)]
    min_interval = 1.0

    results = []
    all_periods = []

    t_drop_list = []
    for i in range(3):
        # 投放时间间隔约束
        if i == 0:
            t_drop_min = 0
        else:
            t_drop_min = t_drop_list[-1] + min_interval
        t_drop_max = 60 if i == 0 else t_drop_min + 20 

        def obj(x):
            theta, v, t_drop, t_delay = x
            if t_drop < t_drop_min or t_drop > t_drop_max:
                return 1e6
            return -calculate_coverage_duration(theta, v, t_drop, t_delay)

        bounds_i = [bounds[0], bounds[1], (t_drop_min, t_drop_max), bounds[3]]
        best_ind, best_fit = genetic_algorithm(obj, bounds_i, pop_size=40, generations=80)
        theta, v, t_drop, t_delay = best_ind
        duration = -best_fit
        t_drop_list.append(t_drop)

        # 计算遮蔽时间段
        periods = get_coverage_period(theta, v, t_drop, t_delay)
        all_periods.append(periods)

        # 计算投放点和起爆点
        heading = np.array([-np.cos(theta), np.sin(theta), 0])
        drop_pos = drone_pos + heading * v * t_drop
        explode_pos = drop_pos + heading * v * t_delay
        explode_pos[2] = drop_pos[2] - 0.5 * g * t_delay**2

        results.append({
            '弹序号': i+1,
            '飞行方向θ(rad)': theta,
            '飞行速度v(m/s)': v,
            '投放时间t_drop(s)': t_drop,
            '起爆延迟t_delay(s)': t_delay,
            '遮蔽时长(s)': duration,
            '投放点x': drop_pos[0],
            '投放点y': drop_pos[1],
            '投放点z': drop_pos[2],
            '起爆点x': explode_pos[0],
            '起爆点y': explode_pos[1],
            '起爆点z': explode_pos[2],
            '遮蔽时间段': periods if periods else []
        })

    total_duration, merged_periods = merge_coverage_periods(all_periods)
    print(f"\n三枚弹总有效遮蔽时长: {total_duration:.2f} s")
    for i, r in enumerate(results):
        print(f"弹{i+1}: 遮蔽时长={r['遮蔽时长(s)']:.2f} s, 投放点=({r['投放点x']:.2f},{r['投放点y']:.2f},{r['投放点z']:.2f}), 起爆点=({r['起爆点x']:.2f},{r['起爆点y']:.2f},{r['起爆点z']:.2f})")
        print(f"  遮蔽时间段: {r['遮蔽时间段']}")

    # 保存到Excel
    df = pd.DataFrame(results)
    df['总有效遮蔽时长(s)'] = ''
    df.at[0, '总有效遮蔽时长(s)'] = total_duration
    df.to_excel('result1_good.xlsx', index=False)
    print("结果已保存到 result1_good.xlsx")

if __name__ == "__main__":
    # 问题3
    print("\n开始问题3求解（FY1投放3枚烟幕干扰弹）...")
    solve_problem3()