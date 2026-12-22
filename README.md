[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25519203.svg)](https://doi.org/10.5281/zenodo.25519203)
[![Tests](https://github.com/mrvnschulte/mutation_model/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/mrvnschulte/mutation_model/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/mrvnschulte/mutation_model/branch/master/graph/badge.svg)](https://codecov.io/gh/mrvnschulte/mutation_model)
[![Documentation](https://img.shields.io/badge/documentation-GitHub%20Pages-blue)](https://mrvnschulte.github.io/mutation_model/)

<p align="center">
  <img src="docs/source/_static/logo.png" alt="Mutation Model logo" width="180">
</p>

# Mutation Model

A mutation and extinction framework for multi-variant infectious disease models with cross-immunity.

## Overview

This package extends the [Cross Immunity Model](https://github.com/mrvnschulte/cross_immunity_model) with functions for introducing and removing variants during a simulation. It provides:

- **Mutation rates** based on variant-specific infectious fractions
- **Mutation transitions** for fixed or stochastically sampled variant parameters
- **Extinction criteria and transitions** for removing variants
- Matrix updates when the number of variants changes
- An independent **SIR model** and single-wave final-size calculations
- Example scripts for final-size, persistence, sensitivity and vaccination analyses

## Installation

For development, clone the repository, change into its root directory and install:

```bash
pip install -e ".[dev]"
```

## Requirements

The package requires:

- Python >= 3.10
- NumPy
- SciPy
- `cross_immunity_model`

The example and analysis scripts additionally use:

- Matplotlib
- Pandas
- `numerical_simulation_of_shsvd`

The numerical simulation package provides the solvers used in the examples.

## Model Description

The mutation model uses the state representation of `cross_immunity_model`. The population is distributed across infectious and protection states; the number of compartments changes when a variant is introduced or removed.

### Mutation

`mutation_probability_function` computes a mutation rate proportional to the sum of infectious fractions across variants. An individual infectious with multiple variants contributes once for each variant.

A mutation transition introduces a new variant by taking the initial infectious fraction from compartments containing the selected parent variant. The requested fraction is limited to the infectious fraction available from that parent.

The package provides transitions with:

- Given transmission, recovery and cross-immunity parameters
- Stochastically sampled cross-immunity and transmission parameters

### Extinction

`extinction_function` compares the smallest variant-specific infectious fraction with an extinction threshold. The final remaining variant is not removed by this criterion.

The available removal transitions select a variant by either its infectious fraction or its transmission-to-recovery ratio. Removal updates the state, model parameters and matrices.

### Infection Counters

Transitions can handle either variant-specific cumulative infection counters or a total cumulative counter. **Using both counter types simultaneously is not supported by the mutation and removal transitions.**

Variant-specific counters count infection events rather than distinct individuals: an individual infected with multiple variants can contribute to multiple counters.

## Project Structure

```
mutation_model/
├── extinction.py             # extinction criteria and variant removal
├── matrices.py               # matrix construction and flow-argument updates
├── mutation_rate.py          # mutation rate for the cross-immunity model
├── mutation_transition.py    # deterministic and stochastic mutation transitions
├── single_wave.py            # SIR final-size equation
└── sir.py                    # independent SIR models and infectious-fraction utilities
```

## Usage

### Introducing a New Variant

The following example applies a mutation transition directly to a one-variant state:

```python
import numpy as np

from cross_immunity_model import construct_matrices, infectious_per_variant
from mutation_model import new_variant_transition_function_with_matrices

# Initial one-variant state: susceptible, recovered, infectious
x = np.array([0.999, 0.0, 0.001])

beta = [0.3]
gamma = [0.1]
sigma = [[1.0]]
b = 0.0

V, G, T, S = construct_matrices(gamma, sigma)

x_new, flow_args, transition_args = (
    new_variant_transition_function_with_matrices(
        t=50.0,
        x=x,
        beta_new=0.35,
        gamma_new=0.1,
        sigma_new=[0.5],
        I_start=0.0001,
        old_beta=beta,
        old_gamma=gamma,
        old_sigma=sigma,
        V=V,
        G=G,
        T=T,
        S=S,
        old_b=b,
        compute_dn_variant=False,
        compute_dn=False,
    )
)

print("Infectious fraction per variant:", infectious_per_variant(x_new))
```

`flow_args` contains the updated model parameters and matrices. `transition_args` contains arguments for a subsequent fixed-time transition.

### Simulating a Fixed Mutation Time

The transition can be used with `solve_hsvd` from `numerical_simulation_of_shsvd`:

```python
import numpy as np

from cross_immunity_model import (
    construct_matrices,
    multi_variant_model_with_matrices,
)
from mutation_model import new_variant_transition_function_with_matrices
from numerical_simulation_of_shsvd import solve_hsvd

initial_infectious = 1e-4

# One-variant state followed by a total infection counter
x0 = np.array([
    1.0 - initial_infectious,
    0.0,
    initial_infectious,
    initial_infectious,
])

beta = [0.3]
gamma = [0.1]
sigma = [[1.0]]
V, G, T, S = construct_matrices(gamma, sigma)

solution = solve_hsvd(
    multi_variant_model_with_matrices,
    x0,
    (0, 200),
    t_eval=np.arange(201),
    jump_times=[50],
    jump_time_transition_function=new_variant_transition_function_with_matrices,
    flow_args=(beta, gamma, sigma, V, G, T, S, 0.0, False, True),
    jump_time_transition_args=(0.35, 0.1, [0.5], initial_infectious),
)

print("Final state:", solution(200))
```

### Computing a Mutation Rate

```python
from mutation_model import mutation_probability_function

# One-variant state: susceptible, recovered, infectious
x = [0.9, 0.0, 0.1]

rate = mutation_probability_function(
    t=0.0,
    x=x,
    mutation_rate=0.2,
    variants=1,
    compute_dn_variant=False,
    compute_dn=False,
)

print("Mutation rate:", rate)
```

### Computing a Single-Wave Final Size

```python
from mutation_model import final_recovered

r0 = 3.0
initial_susceptible = 0.999

recovered = final_recovered(r0, initial_susceptible)
print("Final recovered fraction:", recovered)
```

The equation is solved on the fixed interval `[0, 0.99]`; the solver raises an error if the interval does not bracket a root.

## Example Scripts

| Script | Description |
|--------|-------------|
| `example_mutation_model.py` | Simulation with a fixed mutation time |
| `final_infections_delayed_mutation.py` | Final infections for different introduction times and cross-immunity values |
| `final_infections_one_stochastic_mutation_analytic.py` | Expected final infections using fixed-delay data and the first-mutation-time density |
| `final_infections_one_stochastic_mutation_numeric.py` | Expected final infections with at most one stochastic mutation |
| `final_infections_stochastic_mutations.py` | Expected infections with multiple stochastic mutations |
| `optimal_vaccine_selection.py` | Numerical search for vaccine allocations minimizing expected severe cases |
| `parameter_identification_covid.py` | Sequential parameter fitting to variant-specific COVID-19 data |
| `persistence_cross_immunity_model.py` | Persistence classification for the cross-immunity mutation model |
| `persistence_sir_model.py` | Persistence analysis using independent SIR variants |
| `plot_intensity_first_mutation.py` | First-mutation-time density for an SIR model |
| `sensitivity_analysis_mutation_model.py` | Sensitivity analysis of infectious fractions, reproduction numbers and variant counts |

Several scripts load existing results when `recompute=False`. Before running
them, check their paths, parameters and required input files. Some simulations
can be computationally expensive.

## API Reference

### Mutation

| Function | Description |
|----------|-------------|
| `mutation_probability_function` | Compute the mutation rate from variant-specific infectious fractions |
| `new_variant_transition_function_with_matrices` | Introduce a variant with specified parameters |
| `new_variant_transition_function_fixed_beta_mean` | Introduce a stochastic mutant with transmission rate centered at a fixed mean |

### Extinction

| Function | Description |
|----------|-------------|
| `extinction_function` | Compute the extinction criterion for the least prevalent variant |
| `extinction_transition_function` | Remove the variant with the smallest infectious fraction |
| `extinction_transition_function_least_transmissible` | Remove the variant with the smallest `beta/gamma` ratio |
| `remove_variant` | Remove a selected variant and update the state and solver arguments |

### Matrix Construction

| Function | Description |
|----------|-------------|
| `construct_new_transition_matrix` | Construct the infection transition matrix for the new variant |
| `new_flow_args_with_matrices` | Update model parameters and matrices after introducing a variant |

### SIR Model and Final Size

| Function | Description |
|----------|-------------|
| `sir_model` | Compute derivatives for independent SIR variants |
| `total_infectious` | Combine infectious fractions assuming independent infectious statuses |
| `total_infectious_added` | Sum infectious fractions across variants |
| `mutation_probability_sir` | Compute an SIR mutation rate from the summed infectious fractions |
| `final_recovered_equation` | Evaluate the single-wave final-size residual |
| `final_recovered` | Solve the single-wave final-size equation |

## Tests

Run the test suite from the project root:

```bash
pytest
```

The configuration in `pyproject.toml` enables coverage reporting.

## Documentation

The API documentation is generated automatically from the NumPy-style
docstrings using Sphinx. It includes the public package modules.

From the project root, generate the API pages and build the HTML documentation:

```powershell
sphinx-apidoc --force --separate --module-first `
    -o docs/source/api `
    mutation_model

python -m sphinx -b html docs/source docs/build/html
```

Open the generated documentation with:

```powershell
Start-Process docs/build/html/index.html
```

## Citation

If you use this software in your research, please cite:

[Citation will be added upon publication]

Schulte, M. (2026). *Mutation Model: Version 1.0* (Version v1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25519204

## License

This project is licensed under the [BSD 3-Clause License](LICENSE).

## Author

Marvin Schulte — [marvin.schulte@itwm.fraunhofer.de](mailto:marvin.schulte@itwm.fraunhofer.de)

Department Flow Processes, Division Processes and Materials, Fraunhofer Institute for Industrial Mathematics ITWM  
Department of Mathematics, RPTU University of Kaiserslautern-Landau
