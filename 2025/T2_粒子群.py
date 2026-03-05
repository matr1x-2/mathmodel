import numpy as np
# from pyswarm import pso  # 粒子群优化算法
from scipy.optimize import differential_evolution, minimize, basinhopping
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
g = 10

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

# 自定义PSO类（权重线性递减）
class PSO:
    def __init__(self, func, lb, ub, swarmsize=100, maxiter=200, w_max=0.95, w_min=0.3, c1=2.5, c2=2.5):
        self.func = func
        self.lb = np.array(lb)
        self.ub = np.array(ub)
        self.dim = len(lb)
        self.swarmsize = swarmsize
        self.maxiter = maxiter
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2

    def optimize(self):
        # 初始化粒子位置和速度
        X = np.random.uniform(self.lb, self.ub, (self.swarmsize, self.dim))
        V = np.random.uniform(-abs(self.ub - self.lb), abs(self.ub - self.lb), (self.swarmsize, self.dim))
        P = X.copy()
        P_fitness = np.array([self.func(x) for x in X])
        G = P[np.argmin(P_fitness)]
        G_fitness = np.min(P_fitness)

        for iter in range(self.maxiter):
            w = self.w_max - (self.w_max - self.w_min) * iter / self.maxiter  # 线性递减惯性权重
            for i in range(self.swarmsize):
                r1 = np.random.rand(self.dim)
                r2 = np.random.rand(self.dim)
                V[i] = (w * V[i]
                        + self.c1 * r1 * (P[i] - X[i])
                        + self.c2 * r2 * (G - X[i]))
                X[i] = X[i] + V[i]
                X[i] = np.clip(X[i], self.lb, self.ub)
                fit = self.func(X[i])
                if fit < P_fitness[i]:
                    P[i] = X[i].copy()
                    P_fitness[i] = fit
                    if fit < G_fitness:
                        G = X[i].copy()
                        G_fitness = fit
        return G, G_fitness

# 使用自定义PSO算法
def particle_swarm_optimization():
    lb = [0, 70, 0, 0]
    ub = [30 / 180 * np.pi, 140, 15, 15]
    pso_solver = PSO(objective, lb, ub, swarmsize=100, maxiter=200, w_max=0.95, w_min=0.1, c1=2.5, c2=2.5)
    xopt, fopt = pso_solver.optimize()
    return xopt, fopt

bounds = [(0, 30 / 180 * np.pi), (70, 140), (0, 15), (0, 15)]


print("使用粒子群优化进行优化...")
pso_result, pso_fitness = particle_swarm_optimization()
pso_duration = -pso_fitness
print(f"粒子群优化结果: 遮蔽时长 = {pso_duration:.2f} s")

# 输出优化结果
theta_opt, v_opt, t_drop_opt, t_delay_opt = pso_result
print(f"\n最优飞行方向θ: {theta_opt} rad")
print(f"最优飞行速度v: {v_opt} m/s")
print(f"最优投放时间t_drop: {t_drop_opt} s")
print(f"最优起爆延迟t_delay: {t_delay_opt} s")
print(f"最大遮蔽时长: {pso_duration} s")

# 计算投放点和起爆点
heading_opt = np.array([-np.cos(theta_opt), np.sin(theta_opt), 0])
drop_pos_opt = drone_pos + heading_opt * v_opt * t_drop_opt
explode_pos_opt = drop_pos_opt + heading_opt * v_opt * t_delay_opt
explode_pos_opt[2] = drop_pos_opt[2] - 0.5 * g * t_delay_opt ** 2
print(f"投放点坐标: {drop_pos_opt}")
print(f"起爆点坐标: {explode_pos_opt}")