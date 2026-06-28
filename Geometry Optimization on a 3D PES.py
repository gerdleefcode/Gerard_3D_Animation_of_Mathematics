import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# Potential Energy Surface (PES)
# -----------------------------
def pes(x, y):
    return (
        4.0 * np.exp(-((x - 1.0) ** 2 + (y - 0.8) ** 2) / 1.2)
        - 2.3 * np.exp(-((x + 1.7) ** 2 + (y + 1.7) ** 2) / 0.7)
        - 2.3 * np.exp(-((x - 1.7) ** 2 + (y + 1.7) ** 2) / 0.7)
    )

def grad_pes(x, y):
    # Analytic gradient of the PES
    terms = [
        (4.0, 1.0, 0.8, 1.2),
        (-2.3, -1.7, -1.7, 0.7),
        (-2.3, 1.7, -1.7, 0.7),
    ]
    gx = 0.0
    gy = 0.0
    for amp, cx, cy, s in terms:
        e = np.exp(-(((x - cx) ** 2) + ((y - cy) ** 2)) / s)
        coeff = amp * e * (-2.0 / s)
        gx += coeff * (x - cx)
        gy += coeff * (y - cy)
    return gx, gy

# -----------------------------
# Precompute descent path
# -----------------------------
x, y = 0.7, 0.9   # starting point on the hill
step_size = 0.09
n_steps = 180

path = []
for _ in range(n_steps):
    z = pes(x, y)
    path.append((x, y, z))

    gx, gy = grad_pes(x, y)
    x_new = x - step_size * gx
    y_new = y - step_size * gy

    # Keep inside the plotting window
    x = np.clip(x_new, -5, 5)
    y = np.clip(y_new, -5, 5)

path = np.array(path)
px, py, pz = path[:, 0], path[:, 1], path[:, 2]

# -----------------------------
# Surface grid
# -----------------------------
grid = np.linspace(-5, 5, 220)
X, Y = np.meshgrid(grid, grid)
Z = pes(X, Y)

# -----------------------------
# Plot setup
# -----------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "legend.fontsize": 12,
})

fig = plt.figure(figsize=(6.06, 5.84), dpi=100)
ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(
    X, Y, Z,
    cmap="viridis",
    linewidth=0,
    antialiased=True,
    alpha=0.95,
    rcount=220,
    ccount=220
)

# Moving ball
ball = ax.scatter(
    [px[0]], [py[0]], [pz[0]],
    s=160,
    c="red",
    edgecolors="firebrick",
    linewidths=1.2,
    depthshade=False,
    label="Ball"
)

# Trail behind the ball
trail, = ax.plot([], [], [], color="crimson", lw=2, alpha=0.75)

# Labels and limits
ax.set_title("Geometry Optimization on a 3D PES", pad=12)
ax.set_xlabel("Reaction Coordinate q1", labelpad=14)
ax.set_ylabel("Reaction Coordinate q2", labelpad=14)
ax.set_zlabel("Potential Energy (V)", labelpad=10)

ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
ax.set_zlim(-3, 4.5)

ax.set_xticks([-4, -2, 0, 2, 4])
ax.set_yticks([-4, -2, 0, 2, 4])
ax.set_zticks([-2, -1, 0, 1, 2, 3, 4])

ax.view_init(elev=30, azim=-60)
ax.legend(loc="upper right", frameon=True)
ax.tick_params(labelsize=11)

for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_facecolor((1, 1, 1, 1))
    axis.pane.set_edgecolor((1, 1, 1, 1))

plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.92)

# -----------------------------
# Animation
# -----------------------------
def update(frame):
    xs = px[: frame + 1]
    ys = py[: frame + 1]
    zs = pz[: frame + 1]

    ball._offsets3d = ([xs[-1]], [ys[-1]], [zs[-1]])
    trail.set_data(xs, ys)
    trail.set_3d_properties(zs)
    return ball, trail

ani = FuncAnimation(
    fig,
    update,
    frames=len(px),
    interval=50,
    blit=False,
    repeat=True
)

plt.show()