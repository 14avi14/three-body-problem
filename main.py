import numpy as np
from scipy.integrate import odeint

def system_odes(y, t, m1, m2, m3, G):
    p1, p2, p3 = y[0:3], y[3:6], y[6:9]
    v1, v2, v3 = y[9:12], y[12:15], y[15:18]

    a1 = G * m2 * (p2 - p1) / np.linalg.norm(p2-p1) ** 3 + G * m3 * (p3 - p1) / np.linalg.norm(p3-p1) ** 3
    a2 = G * m3 * (p3 - p2) / np.linalg.norm(p3-p2) ** 3 + G * m1 * (p1 - p2) / np.linalg.norm(p1-p2) ** 3
    a3 = G * m1 * (p1 - p3) / np.linalg.norm(p1-p3) ** 3 + G * m2 * (p2 - p3) / np.linalg.norm(p2-p3) ** 3
    return np.array([v1, v2, v3, a1, a2, a3]).ravel()

G = 1
m1, m2, m3 = 1.0, 1.0, 1.0

initial_conditions = np.array([
    # positions
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    # velocities
    [0.0, 0.0, -0.5],
    [0.0, 1.0, 1],
    [0.0, 0.0, -0.6],
]).ravel() 

total_time = 50
num_points = 5001
time_points = np.linspace(0, total_time, num_points)

solution = odeint(system_odes, initial_conditions, time_points, args=(m1, m2, m3, G)).T 
p1, p2, p3 = solution[0:3], solution[3:6], solution[6:9]
x1, y1, z1 = p1
x2, y2, z2 = p2
x3, y3, z3 = p3

import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.plot(x1[0], y1[0], z1[0], color="red", label="Planet 1")
ax.plot(x2[0], y2[0], z2[0], color="blue", label="Planet 2")
ax.plot(x3[0], y3[0], z3[0], color="green", label="Planet 3")
ax.legend()

for i in range(0, num_points, 20):
    ax.clear()
    ax.set_title("Three Body Problem")
    ax.plot(x1[:i], y1[:i], z1[:i], color="red", label="Planet 1")
    ax.plot(x1[i], y1[i], z1[i], "o", color="red", markersize=10)

    ax.plot(x2[:i], y2[:i], z2[:i], color="blue", label="Planet 2")
    ax.plot(x2[i], y2[i], z2[i], "o", color="blue", markersize=10)

    ax.plot(x3[:i], y3[:i], z3[:i], color="green", label="Planet 3")
    ax.plot(x3[i], y3[i], z3[i], "o", color="green", markersize=10)

    ax.axis([-2, 10, -2, 10, -2, 10])
    plt.pause(0.01)