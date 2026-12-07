
import numpy as np
from numpy import cos, sin, pi
import matplotlib.pyplot as plt

# -----------------------------------------------------
# System parameters
# -----------------------------------------------------



g = 9.81

M = 2.0
m = 1.0

mu = M/m
k = 20.0
kappa = k/m

r_rest = 2.0

Et = 1.0

# -----------------------------------------------------
# Energy and admissible radial interval
# -----------------------------------------------------

def potential(r):
    return 0.5*kappa*(r-r_rest)**2 - g*r

# Turning points: potential(r) = Et

coefficients = [
    0.5*kappa,
    -(kappa*r_rest + g),
    0.5*kappa*r_rest**2 - Et
]

roots = np.roots(coefficients)

real_roots = np.real(roots[np.abs(np.imag(roots)) < 1e-10])
positive_roots = np.sort(real_roots[real_roots > 0])

if len(positive_roots) == 0:
    raise ValueError("No positive radial turning point.")

rmax = positive_roots[-1]

if len(positive_roots) > 1:
    rmin = max(0.01, positive_roots[0])
else:
    rmin = 0.01

if rmin >= rmax:
    raise ValueError("Invalid radial interval.")

# -----------------------------------------------------
# Method parameters
# -----------------------------------------------------

Tmax = 3000
DT = 0.01
Trans = 0

r_stop = 0.01
omega_min = 1e-6

Nsteps = int(np.ceil(Tmax/DT))
dt = Tmax/Nsteps

# -----------------------------------------------------
# Initial conditions: energy surface
# -----------------------------------------------------

r_grid = np.linspace(rmin, rmax, 50)

# Maximum admissible radial velocity

drmax = np.sqrt(
    2*np.max(Et-potential(r_grid))/(1+mu)
)

dr_grid = np.linspace(-drmax, drmax, 20)

R0, DR0 = np.meshgrid(r_grid, dr_grid)

r01 = R0.ravel()
dr01 = DR0.ravel()

# Radicand from the mechanical energy

rad = (
    2*Et
    - (1+mu)*dr01**2
    - kappa*(r01-r_rest)**2
    + 2*g*r01
)

# Admissible initial conditions

valid = (
    (r01 > r_stop)
    & (rad > 0)
)

r01 = r01[valid]
dr01 = dr01[valid]
rad = rad[valid]

n = len(r01)

if n == 0:
    raise ValueError("No admissible initial conditions.")

# Positive angular velocity

w0_flat = np.sqrt(rad)/r01

# Initial state: [r, theta, r_dot, theta_dot]

y = np.concatenate([
    r01,
    np.zeros(n),
    dr01,
    w0_flat
])

# -----------------------------------------------------
# Poincare storage
# -----------------------------------------------------

r_points = [[] for _ in range(n)]
dr_points = [[] for _ in range(n)]

crossing_count = np.zeros(n, dtype=int)
active = np.ones(n, dtype=bool)

max_energy_error = np.zeros(n)

# -----------------------------------------------------
# Equations of motion
# -----------------------------------------------------

def dyn(t, y):

    r = y[:n]
    th = y[n:2*n]
    dr = y[2*n:3*n]
    w = y[3*n:]

    safe_r = np.maximum(r, r_stop)

    d_r = dr
    d_th = w

    d_dr = (
        r*w**2
        + g*cos(th)
        - kappa*(r-r_rest)
    )/(1+mu)

    d_w = -(2*dr*w + g*sin(th))/safe_r

    return np.concatenate([
        d_r,
        d_th,
        d_dr,
        d_w
    ])

# -----------------------------------------------------
# Fourth-order Runge-Kutta method
# -----------------------------------------------------

def rk4(f, t, y, h):

    k1 = h*f(t, y)
    k2 = h*f(t+h/2, y+k1/2)
    k3 = h*f(t+h/2, y+k2/2)
    k4 = h*f(t+h, y+k3)

    return y+(k1+2*k2+2*k3+k4)/6

# -----------------------------------------------------
# Henon's correction at section crossings
# Section: theta = 2*pi*k
# -----------------------------------------------------

def henon_crossing(r, th, dr, w, target):

    def F(theta, z):

        rr, vv, ww = z

        if rr <= r_stop or ww <= omega_min:
            raise ArithmeticError("Invalid crossing")

        acc_r = (
            rr*ww**2
            + g*cos(theta)
            - kappa*(rr-r_rest)
        )/(1+mu)

        acc_theta = (
            -2*vv*ww-g*sin(theta)
        )/rr

        return np.array([
            vv/ww,
            acc_r/ww,
            acc_theta/ww
        ])

    h = target-th

    z = np.array([r, dr, w], dtype=float)

    substeps = max(1, int(np.ceil(abs(h)/0.002)))

    hs = h/substeps

    for j in range(substeps):

        theta = th+j*hs

        z = rk4(F, theta, z, hs)

        if (
            z[0] <= r_stop
            or z[2] <= omega_min
            or not np.all(np.isfinite(z))
        ):
            raise ArithmeticError("Invalid intersection")

    return z[0], z[1]

# -----------------------------------------------------
# Mechanical energy
# -----------------------------------------------------

def energy(r, th, dr, w):

    return (
        0.5*(1+mu)*dr**2
        + 0.5*r**2*w**2
        + 0.5*kappa*(r-r_rest)**2
        - g*r*cos(th)
    )

# -----------------------------------------------------
# Main integration loop
# -----------------------------------------------------

for step in range(Nsteps):

    current_time = step*dt

    y_old = y.copy()

    y_new = rk4(dyn, current_time, y_old, dt)

    r_old = y_old[:n]
    th_old = y_old[n:2*n]
    dr_old = y_old[2*n:3*n]
    w_old = y_old[3*n:]

    r_new = y_new[:n]
    th_new = y_new[n:2*n]
    dr_new = y_new[2*n:3*n]
    w_new = y_new[3*n:]

    # Check valid trajectories

    good = (
        np.isfinite(r_new)
        & np.isfinite(th_new)
        & np.isfinite(dr_new)
        & np.isfinite(w_new)
        & (r_new > r_stop)
        & (r_old > r_stop)
    )

    active &= good

    # Detect upward crossings of theta = 2*pi*k

    target = 2*pi*np.ceil(th_old/(2*pi))

    crossed = (
        active
        & (th_old < target-1e-12)
        & (th_new >= target)
        & (w_new > omega_min)
        & (w_old > omega_min)
    )

    for i in np.flatnonzero(crossed):

        try:

            rr, vv = henon_crossing(
                r_old[i],
                th_old[i],
                dr_old[i],
                w_old[i],
                target[i]
            )

        except (
            ArithmeticError,
            FloatingPointError,
            OverflowError
        ):
            continue

        crossing_count[i] += 1

        if crossing_count[i] > Trans:

            r_points[i].append(rr)
            dr_points[i].append(vv)

    # Keep stopped trajectories inactive

    for part in range(4):

        sl = slice(part*n, (part+1)*n)

        y_new[sl][~active] = y_old[sl][~active]

    y = y_new

    # Energy conservation check

    if step % 100 == 0:

        err = abs(
            energy(r_new, th_new, dr_new, w_new)-Et
        )

        max_energy_error[active] = np.maximum(
            max_energy_error[active],
            err[active]
        )

    if not np.any(active):
        break

# -----------------------------------------------------
# Numerical results
# -----------------------------------------------------

print(f"Trajectories: {n}")
print(f"Still active: {active.sum()}")
print(f"Maximum energy error: {max_energy_error.max():.3e}")

# -----------------------------------------------------
# Colors according to initial condition
# -----------------------------------------------------

colors = [
    'red',
    'orange',
    'yellow',
    'green',
    'blue',
    'purple'
]

orbit_colors = [
    colors[i % len(colors)]
    for i in range(n)
]

# -----------------------------------------------------
# Poincare map
# -----------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

for i in range(n):

    if r_points[i]:

        ax.scatter(
            r_points[i],
            dr_points[i],
            s=1,
            color=orbit_colors[i],
            linewidths=0,
            rasterized=True
        )

# -----------------------------------------------------
# Boundary of the admissible region
# -----------------------------------------------------

rb = np.linspace(rmin, rmax, 400)

vb = np.sqrt(
    np.maximum(
        0,
        2*(Et-potential(rb))/(1+mu)
    )
)

ax.plot(rb, vb, color='black', lw=0.8)
ax.plot(rb, -vb, color='black', lw=0.8)

# -----------------------------------------------------
# Graph formatting
# -----------------------------------------------------

ax.set_xlim(rmin, rmax*1.04)

ax.set_xlabel(r"$r$", fontsize=16)
ax.set_ylabel(r"$\dot{r}$", fontsize=16)

ax.tick_params(axis="both", labelsize=12)

ax.text(
    0.97, 0.97,
    rf'$\mu={mu},\quad E={Et}$',
    transform=ax.transAxes,
    ha='right',
    va='top',
    fontsize=14
)

ax.set_box_aspect(1)

plt.tight_layout()

plt.savefig(
    'SCP.pdf',
    format='pdf',
    bbox_inches='tight',
    dpi=800
)

plt.show()
