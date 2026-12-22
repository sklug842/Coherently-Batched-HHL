
# Coherently Batched HHL: Circuit Architecture and Resource Trade-offs

This repository accompanies the manuscript:

**Coherently Batched HHL: Circuit Architecture and Resource Trade-offs**

Stefan Klug and Maximilian Moll

## Overview

This repository provides the implementation, benchmark datasets, and
experimental results associated with a coherent batching framework for
the Harrow-Hassidim-Lloyd (HHL) algorithm.

The framework shares common circuit components and multiplexes
instance-dependent operations across families of related linear systems.
The experimental evaluation compares batched and unbatched execution
using two Hamiltonian-simulation strategies:

- Shift-sweep simulation
- Trotterized simulation

The experimental evaluation comprises four complementary studies:

- Ideal-execution validation
- Compiled resource evaluation
- Device-calibrated noisy simulation
- Quantum-hardware execution

## Repository Structure

```text
.
├── Code/
│   ├── Benchmark_Generation/
│   │   ├── generate_benchmark_data.py
│   │   └── generate_benchmark_instances.py
│   ├── Experiments/
│   │   ├── hhl_batched_ideal.py
│   │   ├── hhl_batched_complexity.py
│   │   ├── hhl_batched_noisy.py
│   │   └── hhl_batched_hardware.py
│   └── Implementation/
│       └── wrapper_hhl_batched.py
├── Data/
├── Results/
│   ├── Complexity/
│   ├── Hardware/
│   ├── Ideal/
│   └── Noisy/
├── requirements.txt
├── README.md
├── LICENSE
└── LICENSE-CC-BY-4.0
```

- `Code/Implementation/`: HHL implementation, coherent batching,
  Hamiltonian simulation, SWAP-test readout, and circuit resource evaluation.
- `Code/Benchmark_Generation/`: Generation of benchmark instances
  and classical reference quantities.
- `Code/Experiments/`: Scripts for the four experimental studies.
- `Data/`: Benchmark datasets used in the manuscript.
- `Results/`: Original experimental result files underlying the
  reported results.

## Installation

The implementation was tested using Python 3.13.5.

Creating a dedicated Python virtual environment is recommended:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

The package versions used for the experiments are specified in
`requirements.txt`.

All commands below are intended to be executed from the repository
root directory.

## IBM Quantum Configuration

The compiled resource evaluation, device-calibrated noisy simulation,
and quantum-hardware execution require access to IBM Quantum.

Before running these experiments, replace the credential placeholders
in the corresponding experimental scripts with valid IBM Quantum
credentials:

```python
service = QiskitRuntimeService(
    channel  = "ibm_cloud",
    instance = "YOUR_INSTANCE",
    token    = "YOUR_API_TOKEN"
)
```

The hardware backend used in the manuscript is `ibm_aachen`.

Benchmark generation and ideal simulation do not require access
to IBM Quantum.

Do not commit or publish personal IBM Quantum credentials.

## Benchmark Generation

The benchmark datasets consist of families of scaled shifted cycle
Laplacians with a shared normalized right-hand side and a shared
normalized reference state.

The datasets used in the manuscript are provided in `Data/`.

To regenerate all benchmark datasets, execute:

```bash
python Code/Benchmark_Generation/generate_benchmark_data.py
```

The script generates ten datasets:

- Nine configurations with system dimensions n = 4, 8, 16,
  batch sizes K = 4, 8, 16, and threshold factor tau = 2.
- One configuration with n = 4, K = 4, and tau = 4.

Each dataset contains ten benchmark instances.

The regenerated datasets are saved in `Data/`.

Note that executing the benchmark-generation script overwrites
existing benchmark files with the same filenames.

## Experimental Execution

### Ideal Simulation

```bash
python Code/Experiments/hhl_batched_ideal.py 4 4
```

Command-line arguments:

```text
dim n_omegas
```

- `dim`: System dimension (4, 8, or 16).
- `n_omegas`: Number of shifted operators (4, 8, or 16).

The script evaluates both Hamiltonian-simulation strategies in
batched and unbatched execution using ten repetitions per benchmark
instance.

Results are saved in `Results/Ideal/`.

### Compiled Resource Evaluation

```bash
python Code/Experiments/hhl_batched_complexity.py 4 4 -1
```

Command-line arguments:

```text
dim n_omegas stamp
```

- `dim`: System dimension (4, 8, or 16).
- `n_omegas`: Number of shifted operators (4, 8, or 16).
- `stamp`: Checkpoint timestamp or `-1` to start a new experiment.

The script evaluates logical circuit resources and compiled circuit
resources for generic and hardware-specific compilation targets.

Both Hamiltonian-simulation strategies, both execution modes,
both readout configurations, and optimization levels 0 through 3
are considered.

Ten compilation repetitions are performed per benchmark instance.

Results are saved in `Results/Complexity/`.

### Device-Calibrated Noisy Simulation

```bash
python Code/Experiments/hhl_batched_noisy.py 4 4 -1
```

Command-line arguments:

```text
dim n_omegas stamp
```

The reported noisy-simulation study uses n = 4, K = 4,
and tau = 4.

Both Hamiltonian-simulation strategies and execution modes are
evaluated across optimization levels 0 through 3, with ten
repetitions per benchmark instance.

The noise model is derived from the selected IBM Quantum backend.

Results are saved in `Results/Noisy/`.

### Quantum-Hardware Execution

The hardware experiments are executed separately for each benchmark
instance and Hamiltonian-simulation strategy.

Shift-sweep simulation:

```bash
python Code/Experiments/hhl_batched_hardware.py 4 4 -1 0 0 shift-sweep
```

Trotterized simulation:

```bash
python Code/Experiments/hhl_batched_hardware.py 4 4 -1 0 0 trotter
```

Command-line arguments:

```text
dim n_omegas stamp instance delay_hours method
```

- `dim`: System dimension (4).
- `n_omegas`: Number of shifted operators (4).
- `stamp`: Checkpoint timestamp or `-1` to start a new experiment.
- `instance`: Benchmark-instance index (0 through 9).
- `delay_hours`: Optional execution delay in hours (0 for immediate execution).
- `method`: Hamiltonian-simulation strategy (`shift-sweep` or `trotter`).

The reported hardware study uses n = 4, K = 4, tau = 4,
optimization level 3, and ten repetitions per benchmark instance.

The nominal shot budget is 20,000 shots per represented operator,
with matched total shot budgets between batched and unbatched
execution.

Results are saved in `Results/Hardware/`.

Running this script submits actual quantum-hardware jobs and
requires sufficient IBM Quantum execution resources.

## Checkpoint and Resume Functionality

The compiled resource evaluation, noisy simulation, and hardware
execution scripts support checkpoint-based continuation.

To start a new experiment, set the `stamp` argument to `-1`.

To resume an existing experiment, provide the timestamp contained
in the corresponding result filename.

Previously completed benchmark repetitions are skipped automatically.

For hardware execution, the benchmark-instance index and
Hamiltonian-simulation strategy must also match the checkpoint.

## Experimental Results

The repository includes the original experimental result files
underlying the manuscript.

| Study | CSV files | Records |
|---|---:|---:|
| Ideal simulation | 9 | 900 |
| Compiled resource evaluation | 9 | 148,800 |
| Device-calibrated noisy simulation | 1 | 400 |
| Quantum-hardware execution | 20 | 200 |
| Total | 39 | 150,300 |

The hardware results are provided separately for each benchmark
instance and Hamiltonian-simulation strategy.

The original experiment timestamps are retained in the filenames.

The result files contain the estimation metrics, classical reference
quantities, sampling statistics, and circuit resource metrics
applicable to the respective experimental study.

For batched execution, circuit resource metrics in the noisy-simulation
and hardware result files are repeated across the corresponding sweep
members. These entries refer to the same multiplexed circuit and must
not be counted as independent circuit executions.

The definitions of the reported metrics, statistical aggregation
procedures, and experimental protocols are provided in the manuscript
and its Supplementary Information.

## Reproducibility

Deterministic random seeds are used for benchmark generation,
simulator sampling, and circuit transpilation where applicable.

The benchmark-generation scripts were verified to reproduce all
ten original benchmark datasets exactly.

The ideal simulation, compiled resource evaluation, and noisy
simulation scripts were validated through reduced-scale execution
tests.

Installation of the specified dependencies and imports of all
Python modules were additionally verified in a fresh Python
environment.

Hardware-specific compilation, device-calibrated noise models,
and quantum-hardware results may depend on the software environment,
backend configuration, and time-dependent device calibration.

Consequently, newly generated experimental results may differ from
the original results provided in this repository.

## Citation

If you use this repository in your research, please cite the
associated manuscript:

Stefan Klug and Maximilian Moll.
*Coherently Batched HHL: Circuit Architecture and Resource Trade-offs.*

## License

The source code is licensed under the MIT License.

The benchmark datasets, experimental results, and repository
documentation are licensed under the Creative Commons Attribution
4.0 International (CC BY 4.0) License.

See [LICENSE](LICENSE) and [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0)
for the full licensing terms.