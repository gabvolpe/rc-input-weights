'''
3D Representation of a RC
'''
'''
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# -----------------------------
# Parameters
# -----------------------------
n_reservoir_nodes = 30
reservoir_scale = 5.0
fraction_input = 0.4
fraction_output = 0.3
np.random.seed(42)

# -----------------------------
# Create graph
# -----------------------------
G = nx.DiGraph()

# Reservoir nodes randomly inside a sphere
phi = np.random.uniform(0, 2*np.pi, n_reservoir_nodes)
costheta = np.random.uniform(-1, 1, n_reservoir_nodes)
u = np.random.uniform(0, 1, n_reservoir_nodes)
theta = np.arccos(costheta)
r = reservoir_scale * u**(1/3)
x_res = r * np.sin(theta) * np.cos(phi)
y_res = r * np.sin(theta) * np.sin(phi)
z_res = r * np.cos(theta)

for i in range(n_reservoir_nodes):
    G.add_node(i, pos=(x_res[i], y_res[i], z_res[i]))

# Internal reservoir connections (sparse)
for i in range(n_reservoir_nodes):
    for j in range(n_reservoir_nodes):
        if i != j and np.random.rand() < 0.15:
            G.add_edge(i, j)

# -----------------------------
# Input sphere (far from reservoir)
# -----------------------------
input_node = 'input'
input_distance = reservoir_scale * 3.0
G.add_node(input_node, pos=(0, 0, -input_distance))
n_input_edges = int(n_reservoir_nodes * fraction_input)
input_targets = np.random.choice(n_reservoir_nodes, n_input_edges, replace=False)
for target in input_targets:
    G.add_edge(input_node, target)

# -----------------------------
# Output sphere (far from reservoir)
# -----------------------------
output_node = 'output'
G.add_node(output_node, pos=(0, 0, input_distance))
n_output_edges = int(n_reservoir_nodes * fraction_output)
output_sources = np.random.choice(n_reservoir_nodes, n_output_edges, replace=False)
for source in output_sources:
    G.add_edge(source, output_node)

# -----------------------------
# Plotting
# -----------------------------
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')
pos = nx.get_node_attributes(G, 'pos')

# Transparent bubble around reservoir
u_sphere, v_sphere = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
x_sphere = reservoir_scale * np.cos(u_sphere) * np.sin(v_sphere)
y_sphere = reservoir_scale * np.sin(u_sphere) * np.sin(v_sphere)
z_sphere = reservoir_scale * np.cos(v_sphere)
ax.plot_surface(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.1, edgecolor='none')

# Scatter reservoir nodes
xs, ys, zs = zip(*[pos[i] for i in range(n_reservoir_nodes)])
ax.scatter(xs, ys, zs, s=50, c='orange', alpha=0.8)

# Input sphere
x_in, y_in, z_in = pos[input_node]
ax.scatter([x_in], [y_in], [z_in], s=400, c='b', alpha=0.6)

# Output sphere
x_out, y_out, z_out = pos[output_node]
ax.scatter([x_out], [y_out], [z_out], s=200, c='r', alpha=0.6)

# Draw edges
for (i, j) in G.edges():
    x = [pos[i][0], pos[j][0]]
    y = [pos[i][1], pos[j][1]]
    z = [pos[i][2], pos[j][2]]
    if i == input_node:
        ax.plot(x, y, z, c='blue', alpha=0.6, lw=1)
    elif j == output_node:
        ax.plot(x, y, z, c='red', alpha=0.6, lw=1)
    else:
        ax.plot(x, y, z, c='green', alpha=0.3, lw=0.5, linestyle='--')

# Add superscript labels
ax.text(x_in, y_in, z_in+0.5, r'$\mathbf{u}$', color='b', fontsize=12, fontweight='bold')
ax.text(0,0,0, r'$\mathbf{W}_{\mathrm{in}}$', color='k', fontsize=12, fontweight='bold', ha='center')
for i, (x, y, z) in enumerate(zip(xs, ys, zs)):
    ax.text(x, y, z+0.2, r'$\mathbf{x}_%d$'%i, color='orange', fontsize=8)
ax.text(0,0,reservoir_scale+0.8, r'$\mathbf{W}_{\mathrm{out}}$', color='k', fontsize=12, fontweight='bold', ha='center')
ax.text(x_out, y_out, z_out+0.2, r'$y_i$', color='r', fontsize=12, fontweight='bold')

# Remove axes
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
ax.grid(False)
ax.set_axis_off()
plt.show()


#-----------------------------------
# --- 2D Representation of RC-------
#-----------------------------------

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

# -----------------------------
# Parameters
# -----------------------------
n_reservoir_nodes = 20
fraction_input = 0.4
fraction_output = 0.3
np.random.seed(42)

# -----------------------------
# Create graph
# -----------------------------
G = nx.DiGraph()

# Reservoir nodes randomly in a 2D circle
angles = np.linspace(0, 2*np.pi, n_reservoir_nodes, endpoint=False)
radii = np.random.uniform(0.5, 1.0, n_reservoir_nodes)
x_res = radii * np.cos(angles)
y_res = radii * np.sin(angles)
for i in range(n_reservoir_nodes):
    G.add_node(i, pos=(x_res[i], y_res[i]))

# Internal reservoir connections (sparse)
for i in range(n_reservoir_nodes):
    for j in range(n_reservoir_nodes):
        if i != j and np.random.rand() < 0.2:
            G.add_edge(i, j)

# -----------------------------
# Input and output nodes
# -----------------------------
input_node = 'u'
output_node = 'y'
G.add_node(input_node, pos=(0, -2.5))
G.add_node(output_node, pos=(0, 2.5))

# Input → Reservoir connections
n_input_edges = int(n_reservoir_nodes * fraction_input)
input_targets = np.random.choice(n_reservoir_nodes, n_input_edges, replace=False)
for target in input_targets:
    G.add_edge(input_node, target)

# Reservoir → Output connections
n_output_edges = int(n_reservoir_nodes * fraction_output)
output_sources = np.random.choice(n_reservoir_nodes, n_output_edges, replace=False)
for source in output_sources:
    G.add_edge(source, output_node)

# -----------------------------
# Plotting
# -----------------------------
fig, ax = plt.subplots(figsize=(8, 8))

pos = nx.get_node_attributes(G, 'pos')

# Draw internal reservoir connections
for i, j in G.edges():
    if i not in [input_node] and j not in [output_node]:
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                color='green', alpha=0.3, lw=1, linestyle='--')

# Draw input edges
for target in input_targets:
    ax.plot([pos[input_node][0], pos[target][0]],
            [pos[input_node][1], pos[target][1]],
            color='blue', lw=1.5, alpha=0.8)

# Draw output edges
for source in output_sources:
    ax.plot([pos[source][0], pos[output_node][0]],
            [pos[source][1], pos[output_node][1]],
            color='red', lw=1.5, alpha=0.8)

# Draw nodes
ax.scatter(x_res, y_res, s=200, c='orange', zorder=5, label='Reservoir nodes')
ax.scatter([pos[input_node][0]], [pos[input_node][1]], s=400, c='blue', zorder=6, label='Input')
ax.scatter([pos[output_node][0]], [pos[output_node][1]], s=400, c='red', zorder=6, label='Output')

# Draw bubble around reservoir
circle = plt.Circle((0,0), 1.2, color='cyan', alpha=0.1, zorder=1)
ax.add_patch(circle)

# Superscript labels
ax.text(pos[input_node][0], pos[input_node][1]-0.2, r'$\mathbf{u}$', color='blue', fontsize=12, fontweight='bold', ha='center')
for i in range(n_reservoir_nodes):
    ax.text(x_res[i], y_res[i]+0.05, r'$\mathbf{x}_%d$'%i, color='orange', fontsize=8, ha='center')
ax.text(0, 1.35, r'$\mathbf{W}_{\mathrm{out}}$', color='black', fontsize=12, fontweight='bold', ha='center')
ax.text(0, pos[output_node][1]+0.2, r'$y_i$', color='red', fontsize=12, fontweight='bold', ha='center')
ax.text(0, -1.4, r'$\mathbf{W}_{\mathrm{in}}$', color='black', fontsize=12, fontweight='bold', ha='center')

# Remove axes
ax.axis('off')
ax.set_aspect('equal')
plt.tight_layout()
plt.show()
'''

# --------------------------------
# --------------------------------
#     ALTERNATIVE
# --------------------------------
# --------------------------------
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Circle, Rectangle, Ellipse

# -----------------------------
# Colors
# -----------------------------
colors = {
    "reservoir": "#E69F00",    # orange nodes
    "input": "#0072B2",        # blue input sphere
    "output": "#FF1493",       # pink output sphere
    "W_in": "#008B8B",         # teal input connections
    "W_out": "#FF1493",        # "#D55E00" red-orange output connections
    "res_conn": "#008000",     # green for reservoir internal connections
    "circle": "tab:green"      #"gray"
}

# -----------------------------
# Parameters
# -----------------------------
n_reservoir_nodes = 23  # ~10% more nodes
fraction_input = 0.6
fraction_output = 0.5
np.random.seed(42)

# -----------------------------
# Create graph
# -----------------------------
G = nx.DiGraph()

# Compact reservoir nodes (centered)
x_res = np.random.uniform(2.0, 3.5, n_reservoir_nodes)
y_res = np.random.uniform(-0.8, 0.8, n_reservoir_nodes)
for i in range(n_reservoir_nodes):
    G.add_node(i, pos=(x_res[i], y_res[i]))

# Internal reservoir connections (green, some dotted)
for i in range(n_reservoir_nodes):
    for j in range(n_reservoir_nodes):
        if i != j and np.random.rand() < 0.15:
            G.add_edge(i, j, style='solid' if np.random.rand() < 0.85 else 'dotted')

# Input and output nodes
input_node = 'u'
output_node = 'y'
G.add_node(input_node, pos=(-0.5, 0))   # moved closer to reservoir
G.add_node(output_node, pos=(5, 0))

# Input → Reservoir (more connections, shortened)
n_input_edges = int(n_reservoir_nodes * fraction_input)
input_targets = np.random.choice(n_reservoir_nodes, n_input_edges, replace=False)
for target in input_targets:
    G.add_edge(input_node, target, style='solid')

# Reservoir → Output (more connections)
n_output_edges = int(n_reservoir_nodes * fraction_output)
output_sources = np.random.choice(n_reservoir_nodes, n_output_edges, replace=False)
for source in output_sources:
    G.add_edge(source, output_node, style='solid')

# -----------------------------
# Plotting
# -----------------------------
fig, ax = plt.subplots(figsize=(12,5))
pos = nx.get_node_attributes(G, 'pos')

# -----------------------------
# Ellipse highlighting only W_in connections
# -----------------------------
# Coordinates of input and the reservoir nodes it connects to
x_targets, y_targets = zip(*[pos[t] for t in input_targets])
x_in, y_in = pos[input_node]

# Horizontal extent: start just after input sphere
left_edge = x_in + 0.1                 # just after input sphere
right_edge = min(x_targets) + 0.2      # slightly beyond first reservoir nodes
center_x = (left_edge + right_edge) / 2
width = right_edge - left_edge

# Vertical extent: flattened around targets
center_y = np.mean(y_targets)
height = (max(y_targets) - min(y_targets)) * 0.9  # slightly flattened

# Create the ellipse with less bright fill
ellipse = Ellipse((center_x, center_y), width, height,
                  facecolor="#D55E00", alpha=0.08, # gold: "#E1AD01"
                  edgecolor="#D55E00", linewidth=3.0, linestyle='--', zorder=0) #"#D55E00"

# Add ellipse to the axes
ax.add_patch(ellipse)


# Draw internal reservoir edges
for i, j in G.edges():
    if i not in [input_node] and j not in [output_node]:
        style = G[i][j]['style']
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                color=colors["res_conn"], alpha=0.3, lw=0.8,
                linestyle='-' if style=='solid' else ':')

# Input → reservoir connections
for target in input_targets:
    ax.plot([pos[input_node][0], pos[target][0]], [pos[input_node][1], pos[target][1]],
            color=colors["W_in"], lw=1.0, alpha=0.8, linestyle='-')

# Reservoir → output connections
for source in output_sources:
    ax.plot([pos[source][0], pos[output_node][0]], [pos[source][1], pos[output_node][1]],
            color=colors["W_out"], lw=0.6, alpha=0.8, linestyle='-')

# Draw nodes
ax.scatter(x_res, y_res, s=150, c=colors["reservoir"], zorder=5, label='Reservoir nodes')
ax.scatter([pos[input_node][0]], [pos[input_node][1]], s=550, c=colors["input"], zorder=6, label='Input')
ax.scatter([pos[output_node][0]], [pos[output_node][1]], s=350, c=colors["output"], zorder=6, label='Output')

# Transparent circle around reservoir
circle = Circle((np.mean(x_res), np.mean(y_res)), radius=1.2, color=colors["circle"], alpha=0.2, zorder=1)
ax.add_patch(circle)

# Superscript labels
ax.text(pos[input_node][0], pos[input_node][1]-0.3, r'$\mathbf{u}$', color=colors["input"], fontsize=12, fontweight='bold', ha='center')
for i in range(n_reservoir_nodes):
    ax.text(x_res[i], y_res[i]+0.05, r'$\mathbf{x}_%d$'%i, color=colors["reservoir"], fontsize=8, ha='center')
ax.text(pos[output_node][0], pos[output_node][1]+0.2, r'$y_i$', color=colors["output"], fontsize=12, fontweight='bold', ha='center')

# W_in label below input → reservoir connections, slightly left
ax.text(np.mean([pos[input_node][0], np.mean(x_res)])-0.2, -0.5, r'$\mathbf{W}_{\rm in}$',
        fontsize=14, fontweight='bold', ha='center', color=colors["W_in"])

# W_out label above reservoir → output connections
ax.text(np.mean([np.mean(x_res), pos[output_node][0]]) + 0.4, 0.3, r'$\mathbf{W}_{\rm out}$', fontsize=14, fontweight='bold', ha='center', color=colors["W_out"])

# Add W_res label below the green circle surrounding the reservoir
ax.text(np.mean(x_res), np.mean(y_res) - 0.93, r'$\mathbf{W}_{\rm res}$',
        fontsize=14, fontweight='bold', ha='center', color=colors["circle"])

# Clean axes
ax.axis('off')
ax.set_aspect('equal')
plt.tight_layout()
plt.show()


# ------------------------------
# MODIFIED CODE for LateX
# ------------------------------
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Circle, Rectangle, Ellipse

# -----------------------------
# Colors
# -----------------------------
colors = {
    "reservoir": "tab:green",    # #009E73 #E69F00 orange nodes
    "input": "#0072B2",        # blue input sphere
    "output": "#FF1493",       # pink output sphere
    "W_in": "#008B8B",         # teal input connections
    "W_out": "#FF1493",        # "#D55E00" red-orange output connections
    "res_conn": "#FF8C00",     # orange for reservoir internal connections
    "circle": "tab:green"      #"gray"
}

# -----------------------------
# Parameters
# -----------------------------
n_reservoir_nodes = 23  # ~10% more nodes
fraction_input = 0.6
fraction_output = 0.5
np.random.seed(42)

# -----------------------------
# Create graph
# -----------------------------
G = nx.DiGraph()

# Compact reservoir nodes (centered)
x_res = np.random.uniform(2.0, 3.5, n_reservoir_nodes)
y_res = np.random.uniform(-0.8, 0.8, n_reservoir_nodes)
for i in range(n_reservoir_nodes):
    G.add_node(i, pos=(x_res[i], y_res[i]))

# Internal reservoir connections (green, some dotted)
for i in range(n_reservoir_nodes):
    for j in range(n_reservoir_nodes):
        if i != j and np.random.rand() < 0.15:
            G.add_edge(i, j, style='solid' if np.random.rand() < 0.85 else 'dotted')

# Input and output nodes
input_node = 'u'
output_node = 'y'
G.add_node(input_node, pos=(-0.5, 0))   # moved closer to reservoir
G.add_node(output_node, pos=(5, 0))

# Input → Reservoir (more connections, shortened)
n_input_edges = int(n_reservoir_nodes * fraction_input)
input_targets = np.random.choice(n_reservoir_nodes, n_input_edges, replace=False)
for target in input_targets:
    G.add_edge(input_node, target, style='solid')

# Reservoir → Output (more connections)
n_output_edges = int(n_reservoir_nodes * fraction_output)
output_sources = np.random.choice(n_reservoir_nodes, n_output_edges, replace=False)
for source in output_sources:
    G.add_edge(source, output_node, style='solid')

# -----------------------------
# Plotting
# -----------------------------
fig, ax = plt.subplots(figsize=(12,5))
pos = nx.get_node_attributes(G, 'pos')

# -----------------------------
# Ellipse highlighting only W_in connections
# -----------------------------
# Coordinates of input and the reservoir nodes it connects to
x_targets, y_targets = zip(*[pos[t] for t in input_targets])
x_in, y_in = pos[input_node]

# Horizontal extent: start just after input sphere
left_edge = x_in + 0.1                 # just after input sphere
right_edge = min(x_targets) + 0.2      # slightly beyond first reservoir nodes
center_x = (left_edge + right_edge) / 2
width = right_edge - left_edge

# Vertical extent: flattened around targets
center_y = np.mean(y_targets)
height = (max(y_targets) - min(y_targets)) * 0.9  # slightly flattened

# Create the ellipse with less bright fill
ellipse = Ellipse((center_x, center_y), width, height,
                  facecolor="#D55E00", alpha=0.08, # gold: "#E1AD01"
                  edgecolor="#D55E00", linewidth=3.0, linestyle='--', zorder=0) #"#D55E00"

# Add ellipse to the axes
ax.add_patch(ellipse)


# Draw internal reservoir edges
for i, j in G.edges():
    if i not in [input_node] and j not in [output_node]:
        style = G[i][j]['style']
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                color=colors["res_conn"], alpha=0.5, lw=0.9,
                linestyle='-' if style=='solid' else ':')

# Input → reservoir connections
for target in input_targets:
    ax.plot([pos[input_node][0], pos[target][0]], [pos[input_node][1], pos[target][1]],
            color=colors["W_in"], lw=1.0, alpha=0.8, linestyle='-')

# Reservoir → output connections
for source in output_sources:
    ax.plot([pos[source][0], pos[output_node][0]], [pos[source][1], pos[output_node][1]],
            color=colors["W_out"], lw=0.8, alpha=0.8, linestyle='-')

# Draw nodes
ax.scatter(x_res, y_res, s=150, c=colors["reservoir"], zorder=5, label='Reservoir nodes')
ax.scatter([pos[input_node][0]], [pos[input_node][1]], s=550, c=colors["input"], zorder=6, label='Input')
ax.scatter([pos[output_node][0]], [pos[output_node][1]], s=350, c=colors["output"], zorder=6, label='Output')

# Transparent circle around reservoir
circle = Circle((np.mean(x_res), np.mean(y_res)), radius=1.2, color=colors["circle"], alpha=0.2, zorder=1)
ax.add_patch(circle)

# Superscript labels
ax.text(pos[input_node][0], pos[input_node][1]-0.3, r'$\mathbf{u}$', color=colors["input"], fontsize=12, fontweight='bold', ha='center')
'''
for i in range(n_reservoir_nodes):
    ax.text(x_res[i], y_res[i]+0.05, r'$\mathbf{x}_%d$'%i, color=colors["reservoir"], fontsize=8, ha='center')'''
ax.text(pos[output_node][0], pos[output_node][1]+0.2, r'$\mathbf{y}$', color=colors["output"], fontsize=12, fontweight='bold', ha='center')

# W_in label below input → reservoir connections, slightly left
ax.text(np.mean([pos[input_node][0], np.mean(x_res)])-0.2, -0.5, r'$\mathbf{W}_{\rm in}$',
        fontsize=14, fontweight='bold', ha='center', color=colors["W_in"])

# W_out label above reservoir → output connections
ax.text(np.mean([np.mean(x_res), pos[output_node][0]]) + 0.4, 0.3, r'$\mathbf{W}_{\rm out}$', fontsize=14, fontweight='bold', ha='center', color=colors["W_out"])

# Add W_res label below the green circle surrounding the reservoir
ax.text(np.mean(x_res), np.mean(y_res) - 0.93, r'$\mathbf{W}_{\rm res}$',
        fontsize=14, fontweight='bold', ha='center', color=colors["res_conn"]) #color=colors["circle"]

# Clean axes
ax.axis('off')
ax.set_aspect('equal')
plt.tight_layout()
plt.show()

fig.savefig("Fig0-reservoir-win.pdf")   # → true vector graphic