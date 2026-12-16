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
gamma_min, gamma_max, dgamma = 0.0, 1.0, 0.001
gamma = np.round(np.arange(gamma_min, gamma_max+dgamma/2, dgamma), 9)
n_orbitas = len(gamma)

# Parámetros del método numérico
nTrans = 8000
nLyapunov = 16000
steps_per_T = 300
dt = T/steps_per_T

# Estado inicial y perturbación unitaria
R = np.full(n_orbitas, R0)
V = np.full(n_orbitas, V0)
theta = np.full(n_orbitas, theta0)
W = np.full(n_orbitas, W0)
xi = np.full(n_orbitas, 0.5)
y = np.concatenate([R, V, theta, W, xi, xi, xi, xi])

# Dinámica y ecuaciones variacionales en el orden R, V, theta, W
def dyn(tau, y):
    R, V, theta, W, x1, x2, x3, x4 = y.reshape(8, n_orbitas)
    s, c = sin(theta), cos(theta)
    dR = V
    dV = (R*W**2 + a*c - b*(R-1) - alpha_r*V
          + gamma*cos(om*tau))/(1+mu)
    dtheta = W
    dW = -(2*V*W + a*s)/R - alpha_theta*W

    dx1 = x2
    dx2 = ((W**2-b)*x1 - alpha_r*x2 - a*s*x3 + 2*R*W*x4)/(1+mu)
    dx3 = x4
    dx4 = ((2*V*W+a*s)*x1/R**2 - 2*W*x2/R
           - a*c*x3/R - (2*V/R+alpha_theta)*x4)
    return np.concatenate([dR, dV, dtheta, dW, dx1, dx2, dx3, dx4])

# Runge-Kutta de cuarto orden
def rk4(f, t, y, h):
    k1 = h*f(t, y)
    k2 = h*f(t + h/2, y + k1/2)
    k3 = h*f(t + h/2, y + k2/2)
    k4 = h*f(t + h, y + k3)
    return y + (k1 + 2*k2 + 2*k3 + k4)/6

# Integración y renormalización cada periodo
sum_log_norm = np.zeros(n_orbitas)
active = np.ones(n_orbitas, dtype=bool)
for period in range(nTrans + nLyapunov):
    for step in range(steps_per_T):
        tau = (period*steps_per_T + step)*dt
        R, V, theta, W = y[:4*n_orbitas].reshape(4, n_orbitas)
        tension = (mu*(R*W**2 + a*cos(theta)) + b*(R-1)
                   + alpha_r*V - gamma*cos(om*tau))/(1+mu)
        # Excluir toda órbita que pierda tensión o longitud positiva.
        active &= (R > 0) & (tension > 0)
        y_new = rk4(dyn, tau, y, dt)
        y_new.reshape(-1,n_orbitas)[:,~active] = y.reshape(-1,n_orbitas)[:,~active]
        y = y_new

    x1, x2, x3, x4 = y[4*n_orbitas:].reshape(4, n_orbitas)
    norm = np.sqrt(x1**2 + x2**2 + x3**2 + x4**2)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("Revisar la norma de la perturbación.")
    y[4*n_orbitas:] = np.concatenate([x1/norm, x2/norm, x3/norm, x4/norm])
    # Durante el transitorio se renormaliza sin acumular.
    if period >= nTrans:
        sum_log_norm += np.log(norm)
    if (period+1) % 200 == 0:
        print("Periodos completados:", period+1)

# Exponente máximo de Lyapunov por unidad de tiempo adimensional
lambda_max = sum_log_norm/(nLyapunov*T)
lambda_max[~active] = np.nan
print("Órbitas admisibles:", active.sum(), "de", n_orbitas)

# Máximo entre las órbitas que conservaron la tensión
if active.sum() == 0:
    raise ValueError("No hay órbitas admisibles.")

gamma_adm = gamma[active]
lambda_adm = lambda_max[active]
imax = np.argmax(lambda_adm)
gamma_m = gamma_adm[imax]
print("Máximo exponente de Lyapunov:", lambda_adm[imax])
print("Gamma correspondiente:", gamma_m)

# Gráfica del MLE en función de gamma
fig, ax = plt.subplots(figsize=(9, 5.8))
ax.axhline(0, color="0.72", lw=0.85)
ax.plot(gamma, lambda_max, color="blue", lw=0.48)
ax.set_xlabel(r"$\gamma$", fontsize=21)
ax.set_ylabel(r"$\lambda_{\max}$", fontsize=21)
ax.set_xlim(gamma_min, gamma_max)
ticks = np.linspace(gamma_min, gamma_max, 6)
ax.set_xticks(ticks, [f"{v:.1f}" for v in ticks])
ax.tick_params(axis="both", labelsize=15)

# Espacio para los parámetros dentro de la gráfica
ymin = min(0, np.min(lambda_adm))
ymax = max(0, np.max(lambda_adm))
altura = ymax - ymin
ax.set_ylim(ymin - 0.055*altura, ymax + 0.24*altura)

ax.text(0.02, 0.98, f"$k={k}$ N/m", transform=ax.transAxes,
        ha="left", va="top", fontsize=16)
ax.text(0.98, 0.98, f"$\\Omega={om}$", transform=ax.transAxes,
        ha="right", va="top", fontsize=16)
ax.text(0.98, 0.895, f"$\\gamma_m={gamma_m:.3f}$", transform=ax.transAxes,
        ha="right", va="top", fontsize=16)

plt.tight_layout()
plt.savefig("MLE_global.pdf", bbox_inches="tight")
plt.savefig("MLE_global.png", bbox_inches="tight", dpi=320)
plt.show()
