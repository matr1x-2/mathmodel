import numpy as np
import matplotlib.pyplot as plt

# Points
missiles = {
    'M1': (20000, 0, 2000),
    'M2': (19000, 600, 2100),
    'M3': (18000, -600, 1900)
}
drones = {
    'FY1': (17800, 0, 1800),
    'FY2': (12000, 1400, 1400),
    'FY3': (6000, -3000, 700),
    'FY4': (11000, 2000, 1800),
    'FY5': (13000, -2000, 1300)
}
fake_target = (0, 0, 0)
real_target_center = (0, 200, 0)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot missiles
for i, (name, pos) in enumerate(missiles.items()):
    ax.scatter(*pos, color='red', label='missiles' if i == 0 else "")
    ax.text(*pos, name, color='red')

# Plot drones
for i, (name, pos) in enumerate(drones.items()):
    ax.scatter(*pos, color='blue', label='drones' if i == 0 else "")
    ax.text(*pos, name, color='blue')

# Plot fake target
ax.scatter(*fake_target, color='green', label='Fake Target')
ax.text(*fake_target, 'Fake Target', color='green')

# Plot real target center
ax.scatter(*real_target_center, color='orange', label='Real Target Center')
ax.text(*real_target_center, 'Real Target', color='orange')

# Plot cylinder (real target)
radius = 7
height = 10
x_center, y_center, z_center = real_target_center

theta = np.linspace(0, 2 * np.pi, 50)
z = np.linspace(z_center, z_center + height, 30)
theta_grid, z_grid = np.meshgrid(theta, z)
x_grid = x_center + radius * np.cos(theta_grid)
y_grid = y_center + radius * np.sin(theta_grid)

ax.plot_surface(x_grid, y_grid, z_grid, color='orange', alpha=0.3)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.legend()
plt.savefig("initial_graph.png")
plt.show()
