import numpy as np
from numpy import sin, cos, pi
import matplotlib.pyplot as plt

# Parámetros físicos y escalas del proyecto
g = 9.81
M, m = 2.0, 1.0
k_ref = 20.0  # solo fija la unidad de tiempo
r0 = 2.0
mu = M/m
r_eq = r0 + m*g/k_ref
omega0 = np.sqrt(g/r_eq)
a = g/(r0*omega0**2)
k = 19.6  # N/m.
b = k/(m*omega0**2)

# Disipación y fuerza periódica sobre el bloque M
alpha_r = 0.60
alpha_theta = 0.05
om = 2.05
T = 2*pi/om

# Condiciones iniciales
R0 = 1+a/b
V0 = 0.0
theta0 = 0.1
W0 = 0.0

# Amplitudes del forzamiento
gamma_min, gamma_max, dgamma = 0.97090, 0.97106, 0.00000016
gamma = np.round(np.arange(gamma_min, gamma_max+dgamma/2, dgamma), 9)
n_orbitas = len(gamma)

# Parámetros del método numérico
Trans = 8000
Nkeep = 1200
steps_per_T = 300
dt = T/steps_per_T

# Estado inicial
R = np.full(n_orbitas, R0)
V = np.full(n_orbitas, V0)
theta = np.full(n_orbitas, theta0)
W = np.full(n_orbitas, W0)
y = np.concatenate((R, V, theta, W))

# Dinámica del sistema. W es la velocidad angular adimensional.
def dyn(tau, y):
    R = y[:n_orbitas]
    V = y[n_orbitas:2*n_orbitas]
    theta = y[2*n_orbitas:3*n_orbitas]
    W = y[3*n_orbitas:]

    dR = V
    dV = (R*W**2 + a*cos(theta) - b*(R-1)
          - alpha_r*V + gamma*cos(om*tau))/(1+mu)
    dtheta = W
    dW = -(2*V*W + a*sin(theta))/R - alpha_theta*W

    return np.concatenate([dR, dV, dtheta, dW])

# Runge-Kutta de cuarto orden
def rk4(f, t, y, h):
    k1 = h*f(t, y)
    k2 = h*f(t + h/2, y + k1/2)
    k3 = h*f(t + h/2, y + k2/2)
    k4 = h*f(t + h, y + k3)
    return y + (k1 + 2*k2 + 2*k3 + k4)/6

# Almacenamiento estroboscópico
theta_strobe = np.empty((Nkeep, n_orbitas))
W_strobe = np.empty((Nkeep, n_orbitas))
save_index = 0

# Integración
total_periods = Trans + Nkeep
total_steps = total_periods*steps_per_T
active = np.ones(n_orbitas, dtype=bool)
tension_min = np.full(n_orbitas,np.inf)
R_min = np.full(n_orbitas, R0)

for step in range(total_steps):
    current_time = step*dt

    # Tensión adimensional de la cuerda: R*W**2 + a*cos(theta) - dV.
    R = y[:n_orbitas]
    V = y[n_orbitas:2*n_orbitas]
    theta = y[2*n_orbitas:3*n_orbitas]
    W = y[3*n_orbitas:]
    tension = (mu*(R*W**2 + a*cos(theta)) + b*(R-1)
               + alpha_r*V - gamma*cos(om*current_time))/(1+mu)
    # Excluir toda órbita que pierda tensión o longitud positiva.
    tension_min[active] = np.minimum(tension_min[active], tension[active])
    R_min[active] = np.minimum(R_min[active], R[active])
    active &= (R > 0) & (tension > 0)
    y_new = rk4(dyn, current_time, y, dt)
    y_new.reshape(-1,n_orbitas)[:,~active] = y.reshape(-1,n_orbitas)[:,~active]
    y = y_new
    complete_periods = (step + 1)//steps_per_T

    if (step + 1) % steps_per_T == 0:
        if complete_periods > Trans:
            theta_strobe[save_index] = y[2*n_orbitas:3*n_orbitas]
            W_strobe[save_index] = y[3*n_orbitas:]
            save_index += 1

W_strobe[:,~active] = np.nan
print("Órbitas admisibles:", active.sum(), "de", n_orbitas)


# Figura para el póster
fig, ax = plt.subplots(figsize=(9, 6))
for i in range(n_orbitas):
    ax.scatter(np.full(Nkeep, gamma[i]), np.abs(W_strobe[:, i]),
               s=0.12, color='#0646B1', linewidths=0, rasterized=True)
ax.set_ylabel(r'$|\dot{\theta}(nT)|$', fontsize=22)
ax.set_xlabel(r'$\gamma$', fontsize=23)
ax.set_xlim(gamma_min, gamma_max)
ticks = np.linspace(gamma_min, gamma_max, 5)
ax.set_xticks(ticks, [f"{v:.5f}" for v in ticks])
ax.axvline(0.97098, color='#303746', lw=1.2, ls='--', zorder=3)
ax.set_title(r'$k=19.6\ \mathrm{N/m}$', fontsize=18, pad=12)
ax.tick_params(axis='both', labelsize=16, length=6, width=1.2)
ax.set_box_aspect(0.62)
plt.tight_layout()
plt.savefig("Bifurcacion.pdf", format="pdf", bbox_inches="tight", dpi=800)
plt.savefig("Bifurcacion.png", bbox_inches="tight", dpi=320)
plt.show()
