# Read-in Weight Matrix Sensitivity Experiments

This repository contains Python code for experiments investigating how the design of the read-in weight matrix in Reservoir Computing (RC) affects predictive performance and robustness across three benchmark tasks:

- **Sine-to-Cosine<sup>2</sup>** (`sin-to-cos2`)
- **Mackey–Glass** (`mackey-glass`)
- **Lorenz** (`lorenz`)

For each benchmark, the experiments are organized into three Set Constraints (SC1, SC2 and SC3) and two experimental configurations: fixed-reservoir and fixed-readin. Predictive performance is evaluated using the coefficient of determination (R²).

## Requirements

Install the required Python dependencies from the repository root before running any experiments:

```bash
pip install -r requirements.txt
```

## Repository structure

Each benchmark has its own directory containing:

- A data generation script.
- Three subdirectories (`SC1`, `SC2`, `SC3`), each containing the Python scripts for the fixed-reservoir and fixed-readin experiments under the corresponding Set Constraint.
- Evaluation scripts located directly in the benchmark directory, outside the SC subdirectories.

The evaluation scripts can be customized through their supported arguments and configurable parameters, for example, to select Set Constraint 1, 2 or 3.

## Running the experiments

Follow the steps below for each benchmark task.

### 1. Generate the benchmark data

Run the corresponding data generation script in the benchmark directory:

| Benchmark | Data generation script |
| --- | --- |
| Sine-to-Cosine<sup>2</sup> | `gen_sincos_data.py` |
| Mackey–Glass | `gen_mackey-glass_data.py` |
| Lorenz | `gen_lorenz_data.py` |

### 2. Run the experiments

Select the desired Set Constraint (`SC1`, `SC2` or `SC3`) and run the corresponding Python script:

- `*_fixed-readin.py` for the fixed-readin experiments.
- `*_fixed-reservoir.py` for the fixed-reservoir experiments.

Repeat this step for each Set Constraint and experimental configuration of interest.

The experiment scripts generate an `outputs` directory within the corresponding benchmark directory, with subdirectories for the experimental configurations:

```text
outputs/
├── fixed-readin/
│   └── ... (.npy result files)
└── fixed-reservoir/
    └── ... (.npy result files)
```

The numerical results are stored as NumPy (`.npy`) files in the corresponding subdirectory.

### 3. Evaluate the results

Use the evaluation scripts located in the corresponding benchmark directory to analyze and visualize the generated results:

- `evaluate_sc_fixed_readin.py` (or its corresponding variant) for the fixed-readin experiments.
- `evaluate_sc_fixed_reservoir.py` (or its corresponding variant) for the fixed-reservoir experiments.

Adjust the arguments and configurable parameters of the evaluation script to select the desired Set Constraint (1, 2 or 3) and evaluation settings. The evaluation scripts process the saved `.npy` results to evaluate and visualize predictive performance across the experimental runs using the coefficient of determination (R²).
