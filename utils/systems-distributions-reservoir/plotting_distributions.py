import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, laplace, uniform

# ------------------------
# Matplotlib style
# ------------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 13,
    "lines.linewidth": 2,
    "figure.dpi": 150,
})

# ------------------------
# Colors
# ------------------------
color_uniform = "#E69F00"      
color_gaussian = "#0072B2"     
color_double_gaussian = "#FF1493"
color_laplace = "#008B8B"      
color_powerlaw = 'tab:red' #"#D55E00"

# ------------------------
# Parameters
# ------------------------
x = np.linspace(-10, 10, 2000)
a, b = -5, 5
mu, sigma = 0, 1
mu1, sigma1 = -2, 0.8
mu2, sigma2 = 3, 1.2
b_lap = 1
alpha = 2.5

# ------------------------
# PDFs
# ------------------------
uniform_pdf = uniform.pdf(x, loc=a, scale=b-a)
gaussian_pdf = norm.pdf(x, loc=mu, scale=sigma)
double_gaussian_pdf = 0.5*norm.pdf(x, mu1, sigma1) + 0.5*norm.pdf(x, mu2, sigma2)
laplace_pdf = laplace.pdf(x, loc=0, scale=b_lap)

# Symmetric power-law
powerlaw_pdf = np.zeros_like(x)
mask = np.abs(x) > 0.1
powerlaw_pdf[mask] = 0.5 * (alpha-1) * np.abs(x[mask])**(-alpha)

# ------------------------
# Figure with two axes
# ------------------------
fig, ax1 = plt.subplots(figsize=(12, 5))

# Main axis: Uniform, Gaussian, Double Gaussian, Laplace
ax1.plot(x, uniform_pdf, color=color_uniform, label='Uniform')
ax1.fill_between(x, 0, uniform_pdf, color=color_uniform, alpha=0.35) #0.15

ax1.plot(x, gaussian_pdf, color=color_gaussian, label='Gaussian', linestyle='--')
ax1.fill_between(x, 0, gaussian_pdf, color=color_gaussian, alpha=0.35) #0.15

ax1.plot(x, double_gaussian_pdf, color=color_double_gaussian, label='Double Gaussian', linestyle='-.')
ax1.fill_between(x, 0, double_gaussian_pdf, color=color_double_gaussian, alpha=0.35) #0.15

ax1.plot(x, laplace_pdf, color=color_laplace, label='Laplace', linestyle=':')
ax1.fill_between(x, 0, laplace_pdf, color=color_laplace, alpha=0.35) #0.15

ax1.set_xlabel("x")
ax1.set_ylabel("Probability Density")
ax1.set_xlim(-6, 6)
ax1.set_ylim(bottom=-0.005)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# Secondary axis: Symmetric Power-law
ax2 = ax1.twinx()
ax2.plot(x, powerlaw_pdf, color=color_powerlaw, label='(Symmetric) Power-Law')
ax2.fill_between(x, 0, powerlaw_pdf, color=color_powerlaw, alpha=0.3) #0.1
ax2.set_ylabel("Power-Law Density")
ax2.set_ylim(bottom=-0.005)
ax2.spines['top'].set_visible(False)

# ------------------------
# Combined legend (manual)
# ------------------------
lines_labels = [ax.get_legend_handles_labels() for ax in [ax1, ax2]]
lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
ax1.legend(lines, labels, frameon=True, shadow=False, loc='upper right')

plt.tight_layout()
#plt.show()

# -----------Smaller PLOT --------------------------
# --------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, laplace, uniform

# ------------------------
# Matplotlib style (for academic paper)
# ------------------------
plt.rcParams.update({
    "text.usetex": False,                 # use mathtext instead of full LaTeX
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.labelsize": 10,
    "axes.titlesize": 12,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
    "figure.dpi": 150,
})

# ------------------------
# Colors
# ------------------------
color_uniform = "#E69F00"      
color_gaussian = "#0072B2"     
color_double_gaussian = "#FF1493"
color_laplace = "#008B8B"      
color_powerlaw = "#D55E00"

# ------------------------
# Parameters
# ------------------------
x = np.linspace(-6, 6, 2000)  # shortened tails
a, b = -5, 5
mu, sigma = 0, 1
mu1, sigma1 = -2, 0.8
mu2, sigma2 = 3, 1.2
b_lap = 0.5
alpha = 2.5

# ------------------------
# PDFs
# ------------------------
uniform_pdf = uniform.pdf(x, loc=a, scale=b-a)
gaussian_pdf = norm.pdf(x, loc=mu, scale=sigma)
double_gaussian_pdf = 0.5*norm.pdf(x, mu1, sigma1) + 0.5*norm.pdf(x, mu2, sigma2)
laplace_pdf = laplace.pdf(x, loc=0, scale=b_lap)

# Symmetric power-law
powerlaw_pdf = np.zeros_like(x)
mask = np.abs(x) > 0.1
powerlaw_pdf[mask] = 0.5 * (alpha-1) * np.abs(x[mask])**(-alpha)

# ------------------------
# Figure with two axes
# ------------------------
fig, ax1 = plt.subplots(figsize=(6.8, 3.5))  # double-column size

# Main axis: Uniform, Gaussian, Double Gaussian, Laplace
ax1.plot(x, uniform_pdf, color=color_uniform, label='Uniform')
ax1.fill_between(x, 0, uniform_pdf, color=color_uniform, alpha=0.1)

ax1.plot(x, gaussian_pdf, color=color_gaussian, label='Gaussian', linestyle='--')
ax1.fill_between(x, 0, gaussian_pdf, color=color_gaussian, alpha=0.1)

ax1.plot(x, double_gaussian_pdf, color=color_double_gaussian, label='Double Gaussian', linestyle='-.')
ax1.fill_between(x, 0, double_gaussian_pdf, color=color_double_gaussian, alpha=0.1)

ax1.plot(x, laplace_pdf, color=color_laplace, label='Laplace', linestyle=':')
ax1.fill_between(x, 0, laplace_pdf, color=color_laplace, alpha=0.1)

ax1.set_xlabel(r"$x$")
ax1.set_ylabel(r"Probability Density")
ax1.set_xlim(-6, 6)
ax1.set_ylim(bottom=-0.005)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# Secondary axis: Symmetric Power-law
ax2 = ax1.twinx()
ax2.plot(x, powerlaw_pdf, color=color_powerlaw, label='(Symmetric) Power-Law')
ax2.fill_between(x, 0, powerlaw_pdf, color=color_powerlaw, alpha=0.05)
ax2.set_ylabel(r"Power-Law Density")
ax2.set_ylim(bottom=-0.005)
ax2.spines['top'].set_visible(False)

# ------------------------
# Combined legend (manual)
# ------------------------
lines_labels = [ax.get_legend_handles_labels() for ax in [ax1, ax2]]
lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
ax1.legend(lines, labels, frameon=False, loc='upper right')

# ------------------------
# Layout and save for LaTeX
# ------------------------
plt.tight_layout()
#plt.savefig("distributions.pdf", bbox_inches='tight')
plt.show()


# ------------------------
# MODIFIED VERSION for LaTeX
# ------------------------
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, laplace, uniform

# ------------------------
# Matplotlib style (for academic paper)
# ------------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.labelsize": 10,
    "axes.titlesize": 12,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
    "figure.dpi": 150,
})

# ------------------------
# Colors
# ------------------------
color_uniform = "#E69F00"
color_gaussian = "#0072B2"
color_double_gaussian = "#FF1493"
color_laplace = "#008B8B"
color_powerlaw = "#D55E00"

# ------------------------
# Parameters and grid
# ------------------------
w_in_min, w_in_max = -6, 6
w_in = np.linspace(w_in_min, w_in_max, 2000)

# Distribution parameters
mu_g, sigma_g = 0, 1
mu_dg, sigma_dg = 1.5, 1  # symmetric double Gaussian
laplace_loc, laplace_scale = 0, 0.5
uniform_low, uniform_high = -1, 1
alpha = 2  # Power-law exponent

# ------------------------
# PDFs
# ------------------------
uniform_pdf = uniform.pdf(w_in, loc=uniform_low, scale=uniform_high - uniform_low)
gaussian_pdf = norm.pdf(w_in, loc=mu_g, scale=sigma_g)
double_gaussian_pdf = 0.5 * norm.pdf(w_in, loc=-mu_dg, scale=sigma_dg) + 0.5 * norm.pdf(w_in, loc=mu_dg, scale=sigma_dg)
laplace_pdf = laplace.pdf(w_in, loc=laplace_loc, scale=laplace_scale)

powerlaw_pdf = np.zeros_like(w_in)
mask = np.abs(w_in) > 0.1
powerlaw_pdf[mask] = 0.5 * (alpha - 1) * np.abs(w_in[mask]) ** (-alpha)

# ------------------------
# Plot setup
# ------------------------
fig, ax1 = plt.subplots(figsize=(12, 15), dpi=166)

lbl_uniform = rf'Uniform $[\mu=0,\, \mathrm{{sd}}={np.sqrt((uniform_high - uniform_low)**2/12):.2f}]$'
ax1.plot(w_in, uniform_pdf, color=color_uniform, label=lbl_uniform)
ax1.fill_between(w_in, 0, uniform_pdf, color=color_uniform, alpha=0.3)

lbl_gaussian = r'Gaussian $(\mu=0,\ \sigma=1)$'
ax1.plot(w_in, gaussian_pdf, color=color_gaussian, label=lbl_gaussian, linestyle='--')
ax1.fill_between(w_in, 0, gaussian_pdf, color=color_gaussian, alpha=0.3)

lbl_double_gaussian = r'Double Gaussian $(\mu=\pm1.5,\ \sigma=1)$'
ax1.plot(w_in, double_gaussian_pdf, color=color_double_gaussian, label=lbl_double_gaussian, linestyle='-.')
ax1.fill_between(w_in, 0, double_gaussian_pdf, color=color_double_gaussian, alpha=0.3)

lbl_laplace = r'Laplace $(\mu=0,\ b=0.5)$'
ax1.plot(w_in, laplace_pdf, color=color_laplace, label=lbl_laplace, linestyle=':')
ax1.fill_between(w_in, 0, laplace_pdf, color=color_laplace, alpha=0.15)

ax1.set_xlabel("Read-in weight value", fontsize=12)
ax1.set_ylabel(r"Probability Density", fontsize=12)
ax1.set_xlim(w_in_min, w_in_max)
ax1.set_ylim(bottom=-0.005)

# X-axis and numerical ticks
ax1.set_xticks(np.arange(-6, 7, 2))
ax1.tick_params(axis='x', which='major',
                bottom=True, labelbottom=True,
                direction='out', length=4, width=0.8)

# Axis visibility
ax1.spines['bottom'].set_visible(True)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# Secondary axis for power-law
ax2 = ax1.twinx()
lbl_powerlaw = r'Symmetric Power-Law $(\alpha=2)$'
ax2.plot(w_in, powerlaw_pdf, color=color_powerlaw, label=lbl_powerlaw)
ax2.fill_between(w_in, 0, powerlaw_pdf, color=color_powerlaw, alpha=0.05)
ax2.set_ylabel(r"Power-Law Density", fontsize=12)
ax2.set_ylim(bottom=-0.005)
ax2.spines['top'].set_visible(False)

# ------------------------
# Legend with uniform font size for all labels and parameters
# ------------------------
lines_labels = [ax.get_legend_handles_labels() for ax in [ax1, ax2]]
lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
#ax1.legend(lines, labels, frameon=False, loc='upper right', prop={'size': 9})
ax1.legend(lines, labels, frameon=True, loc='upper right', bbox_to_anchor=(0.95, 1), prop={'size':10})

# ------------------------
# Final layout and show
# ------------------------
#plt.tight_layout()
# plt.savefig("distributions.pdf", bbox_inches='tight')
plt.subplots_adjust(bottom=0.10)
plt.show()

fig.savefig("Fig2_distributions_small.pdf")