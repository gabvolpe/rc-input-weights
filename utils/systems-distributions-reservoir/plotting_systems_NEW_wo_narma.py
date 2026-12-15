import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import brainpy as bp
import brainpy.math as bm

# -------------------
# Global Settings
# -------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8
})

colors = {
    "input": "tab:orange",
    "output": "tab:blue",
    "delayed": "#E1AD01",
    "lorenz_X": "tab:red",
    "lorenz_Y": "tab:green",
    "lorenz_Z": "#E1AD01"
}

# -------------------
# Sine-to-Cos² Task
# -------------------
def generate_sine_to_cosine2(
        n_samples=900, frequency=2.0, dt=0.01):

    t = np.arange(n_samples) * dt
    omega = 2 * np.pi * frequency
    x = np.sin(omega * t)
    y = np.cos(omega * t) ** 2

    return t, x, y, dt, n_samples


def plot_sine_to_cosine2(ax_io, ax_time, t, x, y):

    ax_io.plot(
        x, y, '.', alpha=0.5,
        color=colors["output"], markersize=4
    )

    ax_io.set_xlabel(r'Input: $\sin(\omega t)$')
    ax_io.set_ylabel(r'Target: $\cos^2(\omega t)$')

    ax_time.plot(
        t, x, label=r'$\sin(\omega t)$',
        color=colors["input"], lw=1.2
    )

    ax_time.plot(
        t, y, label=r'$\cos^2(\omega t)$',
        color=colors["output"], lw=0.9
    )

    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('Amplitude')
    ax_time.legend(loc='upper right', fontsize=8)


# -------------------
# Mackey-Glass
# -------------------
bm.set_dt(0.05)


class MackeyGlassEq(bp.Dynamic):

    def __init__(self, num, beta=0.2, gamma=0.1,
                 tau=17, n=10):

        super().__init__(num)

        self.beta, self.gamma, self.tau, self.n = (
            beta, gamma, tau, n
        )

        self.delay_len = int(tau / bm.get_dt())

        self.x = bm.Variable(bm.zeros(num))

        self.x_delay = bm.LengthDelay(
            self.x,
            delay_len=self.delay_len,
            initial_delay_data=lambda sh, dtype:
                1.2 + 0.2 * (bm.random.random(sh) - 0.5)
        )

        self.x_oldest = bm.Variable(
            self.x_delay(self.delay_len)
        )

        self.integral = bp.odeint(
            lambda x, t, x_tau:
                self.beta * x_tau / (1 + x_tau**self.n)
                - self.gamma * x,
            method='exp_auto'
        )

    def update(self):

        self.x.value = self.integral(
            self.x.value,
            bp.share['t'],
            self.x_oldest.value,
            bp.share['dt']
        )

        self.x_delay.update(self.x.value)
        self.x_oldest.value = self.x_delay(self.delay_len)


def plot_mackey_glass(ax_io, ax_time, discard=1400):

    eq = MackeyGlassEq(1)

    runner = bp.DSRunner(
        eq, monitors=['x', 'x_oldest']
    )

    runner.run(2000)

    t = runner.mon.ts[discard:]
    x_t = runner.mon.x.flatten()[discard:]
    x_tau = runner.mon.x_oldest.flatten()[discard:]

    ax_io.plot(
        x_tau, x_t, '.', alpha=0.5,
        color=colors["delayed"], markersize=0.3
    )

    ax_io.set_xlabel(r'Delayed: $x(t-\tau)$')
    ax_io.set_ylabel(r'State: $x(t)$')

    ax_time.plot(
        t, x_t, label=r'$x(t)$',
        color=colors["output"], lw=1.1
    )

    ax_time.plot(
        t, x_tau, label=r'$x(t-\tau)$',
        color=colors["delayed"],
        linestyle='dashed', lw=1.3
    )

    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('State')
    ax_time.legend(loc='upper right', fontsize=8)


# -------------------
# Lorenz System
# -------------------
sigma, beta, rho = 10, 8/3, 28


def lorenz(t, state):

    x, y, z = state

    return [
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z
    ]


def plot_lorenz(ax_phase, ax_time):

    t_eval = np.linspace(0, 50, 5000)

    sol = solve_ivp(
        lorenz,
        (0, 50),
        [1, 1, 1],
        t_eval=t_eval
    )

    ax_phase.plot(
        sol.y[0], sol.y[1], '.',
        alpha=0.5,
        color=colors["lorenz_X"],
        markersize=1.5
    )

    ax_phase.set_xlabel("X")
    ax_phase.set_ylabel("Y")

    ax_time.plot(
        t_eval, sol.y[0], label="X",
        color=colors["lorenz_X"], lw=1.3
    )

    ax_time.plot(
        t_eval, sol.y[1], label="Y",
        color=colors["lorenz_Y"], lw=0.8
    )

    ax_time.plot(
        t_eval, sol.y[2], label="Z",
        color=colors["lorenz_Z"], lw=0.8
    )

    ax_time.set_xlabel("Time")
    ax_time.set_ylabel("State")
    ax_time.legend(loc='upper right', fontsize=8)


# -------------------
# Plot all three systems
# -------------------
fig, axs = plt.subplots(
    3, 2,
    figsize=(8.5, 8)
)

# (a) Sine-to-Cos²
t, x_sin, y_cos2, dt_sine, n_sine = (
    generate_sine_to_cosine2()
)

plot_sine_to_cosine2(
    axs[0, 0], axs[0, 1],
    t, x_sin, y_cos2
)

# (b) Mackey-Glass
plot_mackey_glass(
    axs[1, 0], axs[1, 1]
)

# (c) Lorenz
plot_lorenz(
    axs[2, 0], axs[2, 1]
)

# -------------------
# Subplot row labels
# -------------------
for i, label in enumerate(['(a)', '(b)', '(c)']):

    axs[i, 0].text(
        -0.14, 1.18,
        label,
        fontsize=14,
        fontweight='bold',
        va='top',
        ha='left',
        transform=axs[i, 0].transAxes
    )

# -------------------
# Layout optimization
# -------------------
fig.tight_layout(
    pad=0.8,
    h_pad=0.5,
    w_pad=1.5
)

# -------------------
# Save figures
# -------------------
fig.savefig(
    'systems_dynamics_corrected.png',
    dpi=300,
    bbox_inches='tight',
    pad_inches=0.05
)

fig.savefig(
    "Fig1-systems-dynamics_small.pdf",
    bbox_inches='tight',
    pad_inches=0.05
)

plt.show()

print("All three system plots generated successfully!")