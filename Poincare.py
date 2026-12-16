import numpy as np
import matplotlib.pyplot as plt

# Parámetros físicos y escalas
g = 9.81
M, m = 2.0, 1.0
k = 20.0
r0 = 2.0
mu = M/m
r_eq = r0 + m*g/k
omega0 = np.sqrt(g/r_eq)
a = g/(r0*omega0**2)
b = k/(m*omega0**2)
epsilon = 1.0  # Energía adimensional H/(m*r0**2*omega0**2)

Tmax, DT, Trans = 3000.0, 0.01, 0
Nsteps = int(np.ceil(Tmax/DT))
dtau = omega0*Tmax/Nsteps
R_stop = 0.01/r0
W_min = 1e-6/omega0


def potential(R):
    return 0.5*b*(R-1)**2 - a*R


def energy(R, V, theta, W):
    return (0.5*(1+mu)*V**2 + 0.5*(R*W)**2
            + 0.5*b*(R-1)**2 - a*R*np.cos(theta))


def accelerations(R, V, theta, W):
    radial = (R*W**2 + a*np.cos(theta) - b*(R-1))/(1+mu)
    angular = -(2*V*W + a*np.sin(theta))/np.maximum(R, R_stop)
    return radial, angular


def dyn(tau, state):
    R, V, theta, W = state
    dV, dW = accelerations(R, V, theta, W)
    return np.array([V, dV, W, dW])


def rk4(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t+h/2, y+h*k1/2)
    k3 = f(t+h/2, y+h*k2/2)
    k4 = f(t+h, y+h*k3)
    return y + h*(k1+2*k2+2*k3+k4)/6


def henon_crossing(R, V, theta, W, target):
    # Usar theta como variable independiente hasta theta = 2*pi*j.
    def field(angle, z):
        radius, speed, angular_speed = z
        if radius <= R_stop or angular_speed <= W_min:
            raise ArithmeticError
        dV, dW = accelerations(radius, speed, angle, angular_speed)
        return np.array([speed, dV, dW])/angular_speed

    z = np.array([R, V, W])
    delta = target-theta
    count = max(1, int(np.ceil(abs(delta)/0.002)))
    h = delta/count
    for j in range(count):
        z = rk4(field, theta+j*h, z, h)
        if not np.isfinite(z).all() or z[0] <= R_stop or z[2] <= W_min:
            raise ArithmeticError
    return z[0], z[1]


# Puntos de retorno y malla
roots = np.roots([0.5*b, -(b+a), 0.5*b-epsilon])
positive = np.sort(roots.real[(abs(roots.imag) < 1e-10) & (roots.real > 0)])
if positive.size == 0:
    raise ValueError("No hay punto de retorno positivo.")
Rmax = positive[-1]
Rmin = max(R_stop, positive[0]) if positive.size == 2 else R_stop
if Rmin >= Rmax:
    raise ValueError("Intervalo radial vacío.")


R_grid = np.linspace(Rmin, Rmax, 25)
Vmax = np.sqrt(2*np.max(epsilon-potential(R_grid))/(1+mu))
R, V = np.meshgrid(R_grid, np.linspace(-Vmax, Vmax, 20))
rad = 2*(epsilon-potential(R)) - (1+mu)*V**2
valid = (R > R_stop) & (rad > 0)
R, V, W = R[valid], V[valid], np.sqrt(rad[valid])/R[valid]
n = len(R)
if n == 0:
    raise ValueError("No hay condiciones iniciales admisibles.")
y = np.array([R, V, np.zeros(n), W])
points = [[] for _ in range(n)]
crossing_count = np.zeros(n, dtype=int)
active = np.ones(n, dtype=bool)
max_error = 0.0

# Tensión adimensional de la cuerda
def tension(R, V, theta, W):
    return (mu*(R*W**2 + a*np.cos(theta)) + b*(R-1))/(1+mu)

tmin = tension(*y)
print("Tensión inicial no positiva:", np.sum(tmin <= 0))

# Integración
for step in range(Nsteps):
    y_new = rk4(dyn, step*dtau, y, dtau)
    R, V, theta, W = y
    R_new, V_new, theta_new, W_new = y_new
    active &= np.isfinite(y_new).all(axis=0) & (R > R_stop) & (R_new > R_stop)
    if not active.any():
        break
    tmin = np.minimum(tmin, tension(*y_new))
    target = 2*np.pi*np.ceil(theta/(2*np.pi))
    crossed = (active & (theta < target-1e-12) & (theta_new >= target)
               & (W > W_min) & (W_new > W_min))
    for i in np.flatnonzero(crossed):
        try:
            point = henon_crossing(R[i], V[i], theta[i], W[i], target[i])
        except (ArithmeticError, FloatingPointError, OverflowError):
            continue
        crossing_count[i] += 1
        if crossing_count[i] > Trans:
            points[i].append(point)

    if step % 100 == 0 or step == Nsteps-1:
        error = np.abs(energy(*y_new[:, active])-epsilon)
        max_error = max(max_error, error.max())
    y_new[:, ~active] = y[:, ~active]
    y = y_new

print(f"Trayectorias: {n}; activas: {active.sum()}")
print(f"Error máximo de energía adimensional (muestreado): {max_error:.3e}")
print(f"R máximo = {Rmax:.8f}; radio físico máximo = {r0*Rmax:.8f} m")
print("Trayectorias con tensión no positiva:", np.sum(tmin <= 0))

# Solo se muestran las órbitas que mantuvieron tensión positiva.
validas = active & (tmin > 0)
print("Trayectorias admisibles:", validas.sum())
if not any(validas[i] and len(orbit) for i, orbit in enumerate(points)):
    raise ValueError("No se encontraron cruces con tensión positiva.")

# Sección de Poincaré
fig, ax = plt.subplots(figsize=(6.3, 6.3))
colors = ['red', 'orange', 'yellow', 'green', 'blue', 'purple']
for i, orbit in enumerate(points):
    if validas[i] and orbit:
        radii, speeds = np.asarray(orbit).T
        ax.scatter(radii, speeds, s=0.75, color=colors[i % len(colors)],
                   linewidths=0, rasterized=True)

# Frontera de energía en la sección. Usamos los mismos ejes en las dos figuras.
Rc = 1 + a/b
C = 2*epsilon + 2*a + a**2/b
angulo = np.linspace(0, 2*np.pi, 800)
ax.plot(Rc + np.sqrt(C/b)*np.cos(angulo),
        np.sqrt(C/(1+mu))*np.sin(angulo), '--', lw=1.4, color='black')
margen = 0.04*(Rmax-Rmin)
ax.set_xlim(Rmin-margen, Rmax+margen)
V_lim = 1.06*np.sqrt(C/(1+mu))
ax.set_ylim(-V_lim, V_lim)
ax.set_box_aspect(1)

ax.set_xlabel(r'$R = r/r_0$', fontsize=16)
ax.set_ylabel(r'$V = dR/d\tau$', fontsize=16)
physical = ax.secondary_xaxis('top', functions=(lambda R: r0*R, lambda r: r/r0))
physical.set_xlabel(r'$r$ (m)', fontsize=15)
ticks = ax.get_xticks()
physical.set_xticks(r0*ticks)
ax.tick_params(axis='both', labelsize=12)
physical.tick_params(labelsize=12)
ax.set_title(rf'$\mu={mu:g},\qquad \varepsilon={epsilon:g}$', fontsize=15, pad=12)
fig.tight_layout()
fig.savefig('SCP2.pdf', bbox_inches='tight', dpi=600)
fig.savefig('SCP2.png', bbox_inches='tight', dpi=320)
plt.show()
