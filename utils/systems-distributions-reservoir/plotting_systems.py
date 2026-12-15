'''
PLOTTING TASKS:
1)Sine to Cosine2
2)Mackey-Glass
3)Lorenz
4)NARMA-10
'''

#Further adjustments to x-axis labels and NARMA-10
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import brainpy as bp
import brainpy.math as bm
import pandas as pd
'''Visualization of sine to cosine2 task:
omega = 2*np.pi*1.0  # 1 Hz for illustration
t = np.linspace(0, 2.0, 1000)  # 2 s

s = np.sin(omega*t)
s2 = s**2
c2 = np.cos(omega*t)**2
sin2_via_identity = 0.5*(1 - np.cos(2*omega*t))

plt.figure(figsize=(8,3))
plt.plot(t, s, label='sin(ωt)', alpha=0.5)
plt.plot(t, s2, label='sin²(ωt)', linewidth=2)
plt.plot(t, c2, '--', label='cos²(ωt)', alpha=0.9)
plt.plot(t, sin2_via_identity, ':', label='(1 - cos(2ωt))/2', alpha=0.9)
plt.ylim(-0.1, 1.1)
plt.xlabel('t (s)')
plt.ylabel('amplitude')
plt.legend(loc='upper right')
plt.title('Sine vs squared-sine (sin²) — note doubled frequency and DC offset')
plt.tight_layout()
plt.show()
plt.show()

# ---- Sine Wave (old) ----
def generate_sine_wave(n_samples=2000, frequency=1.0, dt=0.01):
    t = np.arange(n_samples) * dt
    omega = 2 * np.pi * frequency
    y = np.sin(omega * t)
    return t, y

def plot_sine_wave(ax_phase, ax_time, t, y):
    ax_phase.plot(y[:-1], y[1:], '.', alpha=0.5, color='tab:red')
    ax_phase.set_xlabel('y(t)')
    ax_phase.set_ylabel('y(t+Δt)')

    ax_time.plot(t, y, label='Sine Wave', color='tab:blue')
    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('Amplitude')
    ax_time.legend()

# ---- Sine-to-Cosine² Task  (Old)----
def generate_sine_to_cosine2(n_samples=2000, frequency=1.0, dt=0.01):
    """
    Generate a sine-to-cosine² task:
    Input: sine wave
    Target: squared cosine wave (cos²)
    """
    t = np.arange(n_samples) * dt
    omega = 2 * np.pi * frequency
    # Input: sine wave
    x = np.sin(omega * t)
    # Target: cosine² wave
    y = np.cos(omega * t) ** 2
    return t, x, y

def plot_sine_to_cosine2(ax_phase, ax_time, t, x, y):
    """
    Plot the phase space (input vs target) and time series.
    """
    # Phase plot (input vs target)
    ax_phase.plot(x, y, '.', alpha=0.5, color='#228B22') # or simply color='tab:orange'
    ax_phase.set_xlabel('sin(ωt)') # ω (omega) is the angular frequency, represents how quickly the wave oscillates, measured in radians per second
    ax_phase.set_ylabel('cos²(ωt)')
    ax_phase.set_title('Sine-to-Cosine² Mapping')

    # Time plot
    ax_time.plot(t, x, label='sin(ωt)', color='orange') ##17becf
    ax_time.plot(t, y, label='cos²(ωt)', color='tab:blue') # #B8476D is dark pink/rasperry. originally tab:pink
    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('Amplitude')
    ax_time.legend()
    ax_time.set_title('Sine-to-Cosine² Task')'''

def generate_sine_to_cosine2(n_samples=2000, frequency=1.0, dt=0.01):
    """
    Generate a sine-to-cos² task:
    Input: sine wave
    Target: squared cosine wave (cos²)
    Also returns derivative of cos² for optional phase-space vertical axis.
    """
    t = np.arange(n_samples) * dt
    omega = 2 * np.pi * frequency
    x = np.sin(omega * t)          # input
    y = np.cos(omega * t) ** 2     # target
    y_dot = -omega * np.sin(2*omega*t)  # derivative of cos²
    return t, x, y, y_dot


def plot_sine_to_cosine2(ax_phase, ax_time, t, x, y, y_dot=None, horizontal_phase=True):
    """
    Plot phase-space and time series for sine-to-cos² task.
    
    Parameters:
    - ax_phase: axis for phase-space
    - ax_time: axis for time series
    - t: time array
    - x: sin(ωt)
    - y: cos²(ωt)
    - y_dot: derivative of y (optional, used if horizontal_phase=False)
    - horizontal_phase: if True, x vs y; if False, y vs dy/dt
    """
    if horizontal_phase:
        # Horizontal phase-space: input vs output
        ax_phase.plot(x, y, '.', alpha=0.5, color='tab:blue') # #228B22 ##228B22
        ax_phase.set_xlabel('sin(ωt)')
        ax_phase.set_ylabel('cos²(ωt)')
    else:
        # Vertical phase-space: y vs derivative
        ax_phase.plot(y, y_dot, lw=1.5, color='tab:pink') # #228B22
        ax_phase.set_xlabel('cos²(ωt)')
        ax_phase.set_ylabel('d/dt cos²(ωt)')

    ax_phase.set_title('Sine-to-Cos² Phase Space')
    ax_phase.grid(True, linestyle=':', alpha=0.6)
    ax_phase.set_aspect('auto')  # horizontal view fits the subplot

    # Time series
    ax_time.plot(t, x, label='sin(ωt)', color='orange')
    ax_time.plot(t, y, label='cos²(ωt)', color='tab:blue')
    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('Amplitude')
    ax_time.legend(fontsize=8)
    ax_time.set_title('Sine-to-Cos² Task')
    ax_time.grid(True, linestyle=':', alpha=0.6)


# ---- Mackey-Glass ----
bm.set_dt(0.05)

class MackeyGlassEq(bp.Dynamic):
    def __init__(self, num, beta=0.2, gamma=0.1, tau=17, n=10):
        super(MackeyGlassEq, self).__init__(num)
        self.beta = beta
        self.gamma = gamma
        self.tau = tau
        self.n = n
        self.delay_len = int(tau / bm.get_dt())

        self.x = bm.Variable(bm.zeros(num))
        self.x_delay = bm.LengthDelay(
            self.x,
            delay_len=self.delay_len,
            initial_delay_data=lambda sh, dtype: 1.2 + 0.2 * (bm.random.random(sh) - 0.5)
        )
        self.x_oldest = bm.Variable(self.x_delay(self.delay_len))

        self.integral = bp.odeint(
            lambda x, t, x_tau: self.beta * x_tau / (1 + x_tau ** self.n) - self.gamma * x,
            method='exp_auto'
        )

    def update(self):
        self.x.value = self.integral(self.x.value, bp.share['t'], self.x_oldest.value, bp.share['dt'])
        self.x_delay.update(self.x.value)
        self.x_oldest.value = self.x_delay(self.delay_len)

def plot_mackey_glass(ax_phase, ax_time, discard=1400):  
    """ 
    discard: number of time steps to drop as transient, by default 600 steps. This is for plotting the steady-state dynamics on the attractor without messy transient startup. 
    """
    eq = MackeyGlassEq(1)
    runner = bp.DSRunner(eq, monitors=['x', 'x_oldest'])
    runner.run(2000)  # run long enough

    # Get results
    time = runner.mon.ts
    x_t = runner.mon.x.flatten()
    x_tau = runner.mon.x_oldest.flatten()

    # ---- Remove initial transients ----
    time = time[discard:]
    x_t = x_t[discard:]
    x_tau = x_tau[discard:]

    # Phase plot
    ax_phase.plot(x_tau, x_t, color='tab:green', linewidth=0.5)
    ax_phase.set_xlabel(r'$x(t - \tau)$')
    ax_phase.set_ylabel(r'$x(t)$')

    # Time series plot
    ax_time.plot(time, x_t, label=r'$x(t)$', color='blue')
    ax_time.plot(time, x_tau, label=r'$x(t - \tau)$', color='red', linestyle='dashed')
    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('State')
    ax_time.legend()


# ---- Lorenz System ----
sigma, beta, rho = 10, 8/3, 28

def lorenz(t, state):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]

def plot_lorenz(ax_phase, ax_time):
    initial_state = [1.0, 1.0, 1.0]
    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 5000)
    sol = solve_ivp(lorenz, t_span, initial_state, t_eval=t_eval)
    df = pd.DataFrame({
        "X": sol.y[0],
        "Y": sol.y[1],
        "Z": sol.y[2],
        "t": t_eval
    })

    ax_phase.plot(df["X"], df["Y"], color='b', linewidth=0.5)
    ax_phase.set_xlabel("X")
    ax_phase.set_ylabel("Y")

    ax_time.plot(df["t"], df["X"], label="X", color="r")
    ax_time.plot(df["t"], df["Y"], label="Y", color="g")
    ax_time.plot(df["t"], df["Z"], label="Z", color="#E1AD01")
    ax_time.set_xlabel("Time (t)")
    ax_time.set_ylabel("State")
    ax_time.legend()

# ---- NARMA-10 ----
def generate_narma10(n_samples=2000, alpha=0.3, beta=0.05, kappa=1.5, rho=0.1, M=10):
    x = np.random.uniform(0, 0.5, n_samples)
    y = np.zeros(n_samples)
    for t in range(M, n_samples - 1):
        y[t+1] = alpha * y[t] + beta * y[t] * np.sum(y[t-M:t]) + kappa * x[t-M] * x[t] + rho
    return x, y
'''plot NARMA with input and output together
def plot_narma10(ax_phase, ax_time, x, y):
    time = np.arange(len(y))
    ax_phase.plot(y[:-1], y[1:], '.', alpha=0.5, color='tab:green')
    ax_phase.set_xlabel('y(t)')
    ax_phase.set_ylabel('y(t+1)')

    ax_time.plot(time, y, label='NARMA-10 Output y(t)', color='tab:blue')
    ax_time.plot(time, x, label='Input x(t)', color='tab:orange', alpha=0.6)
    ax_time.set_xlabel('Time')
    ax_time.set_ylabel('Value')
    ax_time.legend()
    '''
def plot_narma10(ax_phase, ax_time_pair, x, y):
    """
    ax_phase: single axis for phase space
    ax_time_pair: 
        - if one axis -> will be split into two (input/output)
        - if tuple/list of two axes -> used directly
    """
    time = np.arange(len(y))

    # Phase space plot
    ax_phase.plot(y[:-1], y[1:], '.', alpha=0.5, color='r') #'tab:green' #17becf #17becf
    ax_phase.set_xlabel('y(t)')
    ax_phase.set_ylabel('y(t+1)')

    # Handle input/output axes
    if isinstance(ax_time_pair, (list, tuple)):
        ax_input, ax_output = ax_time_pair
    else:
        # split a single axis into two rows, no gap
        divider = ax_time_pair.get_subplotspec().subgridspec(2, 1, hspace=0)
        ax_input = plt.subplot(divider[0], sharex=ax_time_pair)
        ax_output = plt.subplot(divider[1], sharex=ax_time_pair)

    # Input time series (top)
    ax_input.plot(time, x, label='Input x(t)', color='tab:orange')
    #ax_input.legend()
    ax_input.legend(loc='lower left')
    ax_input.set_xticklabels([])   # remove x tick numbers
    ax_input.set_yticklabels([])   # remove y tick numbers

    # Output time series (bottom)
    ax_output.plot(time, y, label='Output y(t)', color='tab:blue')
    ax_output.set_xlabel('Time')
    #ax_output.legend()
    ax_output.legend(loc='lower left')
    ax_output.set_yticklabels([])  # remove y tick numbers


# ---- Plot all in one figure ----
fig, axs = plt.subplots(4, 2, figsize=(7.5, 14))  # Adjusted for two-column layout

# Plot each system
'''#Sine Wave
t_sine, y_sine = generate_sine_wave(n_samples=2000, frequency=2.0, dt=0.01)
plot_sine_wave(axs[0,0], axs[0,1], t_sine, y_sine)'''
# Plot old Sin-to-Cos2
'''
t, x_sine, y_cos2 = generate_sine_to_cosine2(n_samples=900, frequency=2.0, dt=0.01)
plot_sine_to_cosine2(axs[0,0], axs[0,1], t, x_sine, y_cos2)
'''

t, x_sine, y_cos2, y_cos2_dot = generate_sine_to_cosine2(
    n_samples=900, frequency=2.0, dt=0.01
)
plot_sine_to_cosine2(axs[0,0], axs[0,1], t, x_sine, y_cos2, y_cos2_dot)


plot_mackey_glass(axs[1,0], axs[1,1])
plot_lorenz(axs[2,0], axs[2,1])

x_narma, y_narma = generate_narma10(n_samples=250)
plot_narma10(axs[3,0], axs[3,1], x_narma, y_narma)

# Add subplot labels (a), (b), (c), (d) aligned at top-left of each row
row_labels = ['(a)', '(b)', '(c)', '(d)']
for i, label in enumerate(row_labels):
    ax = axs[i, 0]
    ax.text(-0.14, 1.13, label, fontsize=12, fontweight='bold',
            va='top', ha='left', transform=ax.transAxes)

#fig.suptitle('Systems Dynamics - Phase Space and Time Series Plots', fontsize=14, y=0.925)

plt.subplots_adjust(hspace=5.0, wspace=0.00)
plt.tight_layout(rect=[0.05, 0.05, 0.97, 0.90])

for ax_row in axs:
    for ax in ax_row:
        ax.tick_params(axis='x', pad=0.1, labelsize=8)  # Smaller and closer x-labels
        ax.tick_params(axis='y', pad=0.5, labelsize=9)
        ax.yaxis.labelpad = 0
        ax.xaxis.labelpad = 0  # Make x-axis label closer
        ax.set_title("")
        ax.grid(False)

plt.savefig('my_figure.png', dpi=300, bbox_inches='tight')
plt.show()
print("Graph 4 printed..")