import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.helpers import r2_score


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------
SET_CONSTRAINT="3"

RESULTS_DIR=os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-readin"
)

WASHOUT=0


DISTRIBUTIONS=[
    "uniform",
    "gaussian",
    "double_gaussian",
    "laplace",
    "power_law"
]


DIST_LABELS={
    "uniform":"Uniform",
    "gaussian":"Gaussian",
    "double_gaussian":"Double Gaussian",
    "laplace":"Laplace",
    "power_law":"Power Law"
}


DIST_COLORS={
    "uniform":"steelblue",
    "gaussian":"seagreen",
    "double_gaussian":"darkorange",
    "laplace":"mediumpurple",
    "power_law":"crimson"
}



# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
gt=np.load(

    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_ground_truth.npy"
    ),

    allow_pickle=True

)

# correct GT shape -> (10,)
gt=np.asarray(
    gt[0]
).reshape(-1)


preds={

    d:np.load(

        os.path.join(
            RESULTS_DIR,
            f"sc{SET_CONSTRAINT}_timeseries_{d}.npy"
        ),

        allow_pickle=True

    )

    for d in DISTRIBUTIONS
}


print("Loaded:")
print("GT:",gt.shape)

for d in DISTRIBUTIONS:
    print(
        d,
        preds[d].shape
    )



# ------------------------------------------------------------
# OUTER IDS
# ------------------------------------------------------------
OUTER_ID = 49
outer_ids = np.array([OUTER_ID])

# ------------------------------------------------------------
# R² COMPUTATION
# ------------------------------------------------------------
r2_data={
    d:{} for d in DISTRIBUTIONS
}

for d in DISTRIBUTIONS:

    rows=preds[d]

    for oid in outer_ids:

        these=[

            row for row in rows

            if row[0]==oid

        ]

        scores=[]

        for row in these:

            pred=np.asarray(
                row[2]
            ).reshape(-1)

            scores.append(

                r2_score(
                    gt,
                    pred,
                    washout=WASHOUT
                )

            )

        r2_data[d][oid]=np.array(
            scores
        )



# ------------------------------------------------------------
# VIOLIN PLOT FIXED-READIN
# ------------------------------------------------------------
n_dists=len(DISTRIBUTIONS)
n_outer=len(outer_ids)

group_gap=3
group_w=n_dists+group_gap

fig,ax=plt.subplots(
    figsize=(max(
        8,
        1.5*n_outer*n_dists
    ),5)
)


for j,dist in enumerate(
    DISTRIBUTIONS
):

    positions=[
        i*group_w+j
        for i in range(n_outer)
    ]

    vals=[

        r2_data[dist][oid]

        for oid in outer_ids

    ]

    vp=ax.violinplot(
        vals,
        positions=positions,
        widths=.8,
        showmedians=True,
        showextrema=True
    )

    c=DIST_COLORS[dist]

    for pc in vp["bodies"]:

        pc.set_facecolor(c)
        pc.set_alpha(.6)

    for part in (
        "cmedians",
        "cmaxes",
        "cmins",
        "cbars"
    ):
        vp[part].set_color(c)


centers=[
    i*group_w+(n_dists-1)/2
    for i in range(n_outer)
]


ax.set_xticks(
    centers
)

ax.set_xticklabels(
    [
        f"Read-in {i}"
        for i in outer_ids
    ]
)

ax.set_ylabel("R²")

#ax.set_title("NARMA-10")


patches=[mpatches.Patch(facecolor=DIST_COLORS[d],alpha=.6,label=DIST_LABELS[d]) for d in DISTRIBUTIONS]
ax.legend(handles=patches)


all_r2=np.concatenate([

    vals

    for d in DISTRIBUTIONS
    for vals in r2_data[d].values()

])


ax.set_ylim(
    all_r2.min()-0.01*abs(
        all_r2.min()
    ),
    1.0
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_single_FI_violin.png"
    ),
    dpi=150
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_single_FI_violin.pdf"
    )
)

plt.show()

print("Saved violin plot fixed-readin")


####### FIXED-RESERVOIR ##############
import os,sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0,os.path.join(os.path.dirname(__file__),".."))
from utils.helpers import r2_score

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

SET_CONSTRAINT="3"
RESULTS_DIR=os.path.join(os.path.dirname(__file__),"outputs","fixed-reservoir")
WASHOUT=0

DISTRIBUTIONS=["uniform","gaussian","double_gaussian","laplace","power_law"]

DIST_LABELS={
    "uniform":"Uniform",
    "gaussian":"Gaussian",
    "double_gaussian":"Double Gaussian",
    "laplace":"Laplace",
    "power_law":"Power Law"
}

DIST_COLORS={
    "uniform":"steelblue",
    "gaussian":"seagreen",
    "double_gaussian":"darkorange",
    "laplace":"mediumpurple",
    "power_law":"crimson"
}

# ---------------------------------------------------------
# LOAD
# ---------------------------------------------------------

gt=np.load(os.path.join(RESULTS_DIR,f"sc{SET_CONSTRAINT}_ground_truth.npy"),allow_pickle=True)
gt_seq=gt[0].squeeze()

preds={}
for dist in DISTRIBUTIONS:
    preds[dist]=np.load(os.path.join(RESULTS_DIR,f"sc{SET_CONSTRAINT}_timeseries_{dist}.npy"),allow_pickle=True)

print("Ground truth shape:",gt.shape)
for dist in DISTRIBUTIONS:
    print(f"{dist:20s}:",preds[dist].shape[0],"rows")

# ---------------------------------------------------------
# R²
# ---------------------------------------------------------
OUTER_ID = 49
outer_ids = np.array([OUTER_ID])
r2_data={d:{} for d in DISTRIBUTIONS}

for dist in DISTRIBUTIONS:
    data=preds[dist]
    for oid in outer_ids:
        rows=data[data[:,0]==oid]
        r2_data[dist][oid]=np.array([
            r2_score(gt_seq,row[2].squeeze(),washout=WASHOUT)
            for row in rows
        ])

# ---------------------------------------------------------
# VIOLINS
# ---------------------------------------------------------

n_dists=len(DISTRIBUTIONS)
n_outer=len(outer_ids)
group_gap=3
group_w=n_dists+group_gap

fig,ax=plt.subplots(
    figsize=(max(
        8,
        1.5*n_outer*n_dists
    ),5)
)

for j,dist in enumerate(DISTRIBUTIONS):
    pos=[i*group_w+j for i in range(n_outer)]
    vals=[r2_data[dist][oid] for oid in outer_ids]

    vp=ax.violinplot(vals,positions=pos,widths=.8,showmedians=True,showextrema=True)

    c=DIST_COLORS[dist]
    for b in vp["bodies"]:
        b.set_facecolor(c)
        b.set_alpha(.6)

    for p in ["cmedians","cmins","cmaxes","cbars"]:
        vp[p].set_color(c)
        vp[p].set_linewidth(1.5)

centers=[i*group_w+(n_dists-1)/2 for i in range(n_outer)]
ax.set_title("NARMA-10")
ax.set_xticks(centers)
ax.set_xticklabels([f"Reservoir {i}" for i in outer_ids])
ax.set_ylabel("R²")
ax.axhline(0,color="black",linestyle="--",alpha=.4)

patches=[mpatches.Patch(facecolor=DIST_COLORS[d],alpha=.6,label=DIST_LABELS[d]) for d in DISTRIBUTIONS]
ax.legend(handles=patches,loc="lower right")

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR,f"sc{SET_CONSTRAINT}_r2_single_FR_violin.png"),dpi=150); plt.savefig(os.path.join(RESULTS_DIR,f"sc{SET_CONSTRAINT}_r2_single_FR_violin.pdf"))
plt.show()
