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
theta0 = np.array([0.06, 0.08, 0.10, 0.12, 0.14, 0.16])  # rad
W0 = 0.0

# Un ángulo inicial por órbita
gamma = 0.97098
n_orbitas = len(theta0)

# Parámetros del método numérico
Trans = 2000
Nkeep = 800
steps_per_T = 300
dt = T/steps_per_T

# Estado inicial
R = np.full(n_orbitas, R0)
V = np.full(n_orbitas, V0)
theta = theta0.copy()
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
R_strobe = np.empty((Nkeep, n_orbitas))
V_strobe = np.empty((Nkeep, n_orbitas))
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
            R_strobe[save_index] = y[:n_orbitas]
            V_strobe[save_index] = y[n_orbitas:2*n_orbitas]
            save_index += 1

if not active.any():
    raise ValueError("Ninguna órbita admisible.")
print("Ángulos iniciales admisibles (rad)", theta0[active])
print("Tensión mínima adimensional", tension_min[active])
print("Radio mínimo adimensional", R_min[active])
np.savez("Retornos_RV_800.npz", R_strobe=R_strobe[:, active],
         V_strobe=V_strobe[:, active], theta0=theta0[active])

# Figura para el póster
fig, ax = plt.subplots(figsize=(9, 6))
colors = ['#0055C8', '#E86B00', '#00816B', '#B32358', '#7039BD', '#008EBB']
for i in range(n_orbitas):
    if active[i]:
        ax.scatter(R_strobe[:, i], V_strobe[:, i], s=1.6, alpha=0.78,
                   color=colors[i % len(colors)], linewidths=0,
                   rasterized=True)

ax.set_xlabel(r'$R(nT)$', fontsize=22)
ax.set_ylabel(r'$\dot R(nT)$', fontsize=22)
ax.set_title(rf'$k={k:g}\ \mathrm{{N/m}},\qquad \gamma={gamma:.5f}$', fontsize=18, pad=12)
ax.margins(0.07, 0.08)
ax.tick_params(axis='both', labelsize=16, length=6, width=1.2)
ax.set_box_aspect(0.62)
plt.tight_layout()
plt.savefig("Mapa_RV.pdf", format="pdf", bbox_inches="tight", dpi=800)
plt.savefig("Mapa_RV.png", bbox_inches="tight", dpi=320)
plt.show()
