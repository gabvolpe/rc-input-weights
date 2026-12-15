import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import brainpy as bp
import brainpy.math as bm
import pandas as pd

# -------------------
# Global Settings
# -------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8
})

colors = {
    "input": "tab:orange",
    "output": "tab:blue",
    "delayed": "#E1AD01", # "tab:green"
    "lorenz_X": "tab:red",
    "lorenz_Y": "tab:green",
    "lorenz_Z": "#E1AD01"
}

# -------------------
# Sine-to-Cos² Task
# -------------------
def generate_sine_to_cosine2(n_samples=900, frequency=2.0, dt=0.01):
    t = np.arange(n_samples) * dt
    omega = 2 * np.pi * frequency
    x = np.sin(omega * t)
    y = np.cos(omega * t) ** 2
    return t, x, y, dt, n_samples

def plot_sine_to_cosine2(ax_io, ax_time, t, x, y):
    # Input-Output (not classical phase space)
    ax_io.plot(x, y, '.', alpha=0.5, color=colors["output"], markersize=4)
    ax_io.set_xlabel(r'Input: $\sin(\omega t)$')
    ax_io.set_ylabel(r'Target: $\cos^2(\omega t)$')
    #ax_io.set_title('Sine-to-Cos² Input-Output')
    #ax_io.grid(False, linestyle=':', alpha=0.6)
    
    ax_time.plot(t, x, label='$\sin(\omega t)$', color=colors["input"], lw=1.2)
    ax_time.plot(t, y, label='$\cos^2(\omega t)$', color=colors["output"], lw=0.9)
    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('Amplitude')
    ax_time.legend(loc='upper right', fontsize=8)
    #ax_time.grid(False, linestyle=':', alpha=0.6)
    '''ax_time.text(0.95, 0.9, f'ΔT={t[1]-t[0]:.3f}, N_train={len(t)}',
                transform=ax_time.transAxes, fontsize=7, ha='right', va='top')'''

# -------------------
# Mackey-Glass
# -------------------
bm.set_dt(0.05)
class MackeyGlassEq(bp.Dynamic):
    def __init__(self, num, beta=0.2, gamma=0.1, tau=17, n=10):
        super().__init__(num)
        self.beta, self.gamma, self.tau, self.n = beta, gamma, tau, n
        self.delay_len = int(tau / bm.get_dt())
        self.x = bm.Variable(bm.zeros(num))
        self.x_delay = bm.LengthDelay(
            self.x, delay_len=self.delay_len,
            initial_delay_data=lambda sh, dtype: 1.2 + 0.2*(bm.random.random(sh)-0.5)
        )
        self.x_oldest = bm.Variable(self.x_delay(self.delay_len))
        self.integral = bp.odeint(
            lambda x, t, x_tau: self.beta*x_tau/(1+x_tau**self.n) - self.gamma*x,
            method='exp_auto'
        )
    def update(self):
        self.x.value = self.integral(self.x.value, bp.share['t'], self.x_oldest.value, bp.share['dt'])
        self.x_delay.update(self.x.value)
        self.x_oldest.value = self.x_delay(self.delay_len)

def plot_mackey_glass(ax_io, ax_time, discard=1400):
    eq = MackeyGlassEq(1)
    runner = bp.DSRunner(eq, monitors=['x','x_oldest'])
    runner.run(2000)
    
    t = runner.mon.ts[discard:]
    x_t = runner.mon.x.flatten()[discard:]
    x_tau = runner.mon.x_oldest.flatten()[discard:]

    ax_io.plot(x_tau, x_t, '.', alpha=0.5, color=colors["delayed"], markersize=0.3)
    ax_io.set_xlabel(r'Delayed: $x(t-\tau)$')
    ax_io.set_ylabel(r'State: $x(t)$')
    #ax_io.set_title('Mackey-Glass Delay-Coordinate')
    #ax_io.grid(False, linestyle=':', alpha=0.6)
    
    ax_time.plot(t, x_t, label='x(t)', color=colors["output"], lw=1.1)
    ax_time.plot(t, x_tau, label='x(t-τ)', color=colors["delayed"], linestyle='dashed', lw=1.3)
    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('State')
    ax_time.legend(loc='upper right', fontsize=8)
    '''ax_time.text(0.95, 0.9, f'ΔT={bm.get_dt():.2f}, N_train={len(t)}',
                 transform=ax_time.transAxes, fontsize=7, ha='right', va='top')'''

# -------------------
# Lorenz System
# -------------------
sigma, beta, rho = 10, 8/3, 28
def lorenz(t, state):
    x, y, z = state
    return [sigma*(y-x), x*(rho-z)-y, x*y - beta*z]

def plot_lorenz(ax_phase, ax_time):
    t_eval = np.linspace(0,50,5000)
    sol = solve_ivp(lorenz, (0,50), [1,1,1], t_eval=t_eval)
    
    ax_phase.plot(sol.y[0], sol.y[1], '.', alpha=0.5, color=colors["lorenz_X"], markersize=1.5)
    ax_phase.set_xlabel("X")
    ax_phase.set_ylabel("Y")
    #ax_phase.set_title("Lorenz Phase Space")
    #ax_phase.grid(False, linestyle=':', alpha=0.6)
    
    ax_time.plot(t_eval, sol.y[0], label="X", color=colors["lorenz_X"], lw=1.3)
    ax_time.plot(t_eval, sol.y[1], label="Y", color=colors["lorenz_Y"], lw=0.8)
    ax_time.plot(t_eval, sol.y[2], label="Z", color=colors["lorenz_Z"], lw=0.8)
    ax_time.set_xlabel("Time")
    ax_time.set_ylabel("State")
    ax_time.legend(loc='upper right', fontsize=8)
    '''ax_time.text(0.95, 0.9, f'ΔT={t_eval[1]-t_eval[0]:.3f}, N_train={len(t_eval)}',
                 transform=ax_time.transAxes, fontsize=7, ha='right', va='top')'''

# -------------------
# NARMA-10
# -------------------
def generate_narma10(n_samples=250, alpha=0.3, beta=0.05, kappa=1.5, rho_val=0.1, M=10):
    x = np.random.uniform(0,0.5,n_samples)
    y = np.zeros(n_samples)
    for t in range(M,n_samples-1):
        y[t+1] = alpha*y[t] + beta*y[t]*np.sum(y[t-M:t]) + kappa*x[t-M]*x[t] + rho_val
    return x,y

def plot_narma10(ax_io, ax_time_pair, x, y):
    time = np.arange(len(y))
    ax_io.plot(y[:-1], y[1:], '.', alpha=0.5, color=colors["output"], markersize=5)
    ax_io.set_xlabel('y(t)')
    ax_io.set_ylabel('y(t+1)')
    #ax_io.set_title('NARMA-10 Delay-Coordinate')
    #ax_io.grid(False, linestyle=':', alpha=0.6)

    if isinstance(ax_time_pair, (list,tuple)):
        ax_input, ax_output = ax_time_pair
    else:
        divider = ax_time_pair.get_subplotspec().subgridspec(2,1,hspace=0)
        ax_input = plt.subplot(divider[0], sharex=ax_time_pair)
        ax_output = plt.subplot(divider[1], sharex=ax_time_pair)
    
    ax_input.plot(time, x, label='Input x(t)', color=colors["input"], lw=0.8, alpha=1.0)
    ax_input.set_xticklabels([])
    ax_input.set_yticklabels([])
    ax_input.legend(loc='lower left', fontsize=7)

    ax_output.plot(time, y, label='Output y(t)', color=colors["output"], lw=0.8, alpha=1.0)
    ax_output.set_xlabel('Time')
    ax_output.set_yticklabels([])
    ax_output.legend(loc='lower left', fontsize=7)
    '''ax_output.text(0.95, 0.9, f'ΔT=1, N_train={len(y)}', transform=ax_output.transAxes,
                   fontsize=7, ha='right', va='top')'''

# -------------------
# Plot all systems
# -------------------
fig, axs = plt.subplots(4,2, figsize=(7.5,14))

# Sine-to-Cos²
t, x_sin, y_cos2, dt_sine, n_sine = generate_sine_to_cosine2()
plot_sine_to_cosine2(axs[0,0], axs[0,1], t, x_sin, y_cos2)

# Mackey-Glass
plot_mackey_glass(axs[1,0], axs[1,1])

# Lorenz
plot_lorenz(axs[2,0], axs[2,1])

# NARMA-10
x_narma, y_narma = generate_narma10()
plot_narma10(axs[3,0], axs[3,1], x_narma, y_narma)

# Add subplot row labels
for i, label in enumerate(['(a)','(b)','(c)','(d)']):
    axs[i,0].text(-0.14, 1.13, label, fontsize=12, fontweight='bold',
                   va='top', ha='left', transform=axs[i,0].transAxes)

plt.subplots_adjust(hspace=1.0, wspace=0.00)
plt.tight_layout(rect=[0.05, 0.05, 0.97, 0.90])
plt.savefig('systems_dynamics_corrected.png', dpi=300, bbox_inches='tight')
plt.show()
print("All system plots generated with corrected phase/delay labeling and thin lines!")

fig.savefig("Fig1-systems-dynamics_small.pdf", bbox_inches='tight')