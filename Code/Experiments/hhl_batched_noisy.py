
from pathlib import Path

import pandas as pd
import time
import sys
import hashlib
import datetime
import os
import psutil
import gc

from qiskit_ibm_runtime import QiskitRuntimeService


# Define repository paths.
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "Data"
RESULTS_DIR = ROOT_DIR / "Results" / "Noisy"

# Import the HHL implementation.
sys.path.insert(0, str(ROOT_DIR / "Code" / "Implementation"))

from wrapper_hhl_batched import wrapper_HHL_batched


# Monitor the resident memory usage of the current process.
process = psutil.Process(os.getpid())


def print_memory(label=""):
    """Print the resident memory usage in GB."""

    rss_gb = process.memory_info().rss / 1024**3
    print(f"[MEM] {label}: {rss_gb:.3f} GB RSS")


def seed_of(dim, n_om, x, opt, hflag, batched, i, run=None):
    """Generate deterministic transpilation and sampling seeds.

    Transpilation seeds remain fixed across repetitions.
    Sampling seeds additionally depend on the repetition index.
    """

    s = f"{dim}:{n_om}:{x}:{opt}:{hflag}:{batched}:{i}"

    if run is not None:
        s += f":{run}"

    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


if __name__ == "__main__":

    start_script = time.time()

    # Read the benchmark configuration and checkpoint timestamp.
    dim = int(sys.argv[1])
    n_omegas = int(sys.argv[2])
    stamp = str(sys.argv[3])

    # Hardware backend used to construct the noise model.
    backend = "ibm_aachen"

    # Initialize the IBM Quantum Runtime service.
    # Replace the placeholders with your own IBM Quantum credentials.
    service = QiskitRuntimeService(
        channel  = "ibm_cloud",
        instance = "YOUR_INSTANCE",
        token    = "YOUR_API_TOKEN"
    )

    # The noisy-simulation study uses n=4, K=4, and tau=4.
    if (dim, n_omegas) != (4, 4):
        raise ValueError(
            "The published noisy-simulation study uses dim=4 "
            "and n_omegas=4."
        )

    # Load the corresponding benchmark dataset.
    df = pd.read_pickle(
        DATA_DIR / "Testset_dim4_tau4.pkl"
    )

    # Experimental settings.
    n_runs = 10

    METRICS = ["prob0", "overlap_sq", "x_q", "rel_error"]

    # Map output column names to the corresponding wrapper keys.
    KEY = {"rel_error": "rel_err"}

    OPT_LEVELS = [0, 1, 2, 3]

    # Set the phase-register width for each system dimension.
    if dim == 4:
        nl2 = 4
    if dim == 8:
        nl2 = 6
    if dim == 16:
        nl2 = 8

    # Create the output directory if necessary.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Resume an existing experiment or initialize a new checkpoint.
    if stamp != "-1":

        checkpoint_file = RESULTS_DIR / (
            f"Results_dim{dim}_omegas{n_omegas}_tau4_"
            f"Simulator_{backend}_{stamp}.csv"
        )

        old_results = pd.read_csv(checkpoint_file)
        record_store_sim = old_results.to_dict("records")

        print(f"Resuming from: {checkpoint_file}")
        print(f"Completed records: {len(record_store_sim)}")

    else:

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        checkpoint_file = RESULTS_DIR / (
            f"Results_dim{dim}_omegas{n_omegas}_tau4_"
            f"Simulator_{backend}_{stamp}.csv"
        )

        record_store_sim = []

        print(f"Starting new run: {checkpoint_file}")

    # Identify previously completed benchmark repetitions.
    completed = {
        (int(r["row"]), int(r["run"]))
        for r in record_store_sim
    }

    print(f"\nCompleted: {completed}")
    print(f"\nStamp: {stamp}")

    # Iterate over all benchmark instances.
    for x in range(len(df)):

        A                = df.loc[x, "A"]
        omegas           = df.loc[x, "omegas"]
        alpha            = df.loc[x, "alpha"]
        b_norm           = df.loc[x, "b_norm"]
        c_norm           = df.loc[x, "c_norm"]
        shots_per_matrix = df.loc[x, "shots_per_matrix"]

        print(
            f"\nRow {x} / {len(df)-1}: "
            "Noisy Simulation + SWAP Test"
        )

        start_row = time.time()

        # Repeat each benchmark instance.
        for run in range(n_runs):

            # Skip previously completed repetitions.
            if (x, run) in completed:
                print(
                    f"Skipping row={x}, run={run}: "
                    "already completed"
                )
                continue

            print_memory(f"row={x}, run={run} START")

            # Evaluate all four transpiler optimization levels.
            for opt_lvl in OPT_LEVELS:

                start = time.time()

                print(f"\nOptimization level: {opt_lvl}")

                rec = {
                    "row":                x,
                    "run":                run,
                    "dim":                dim,
                    "K":                  len(A),
                    "nl2":                nl2,
                    "n_shots_per_matrix": shots_per_matrix,
                    "optimization_level": opt_lvl,
                    "backend":            backend,
                }

                # Evaluate both Hamiltonian-simulation strategies
                # in batched and unbatched execution modes.
                for hflag, batched in [
                    ("shift-sweep", 1),
                    ("shift-sweep", 0),
                    ("trotter",     1),
                    ("trotter",     0),
                ]:

                    base = (
                        hflag.split("-")[0]
                        + ("_b" if batched else "_u")
                    )

                    # Batched execution uses one circuit for the sweep.
                    # Unbatched execution uses one circuit per operator.
                    n_mat_runs = 1 if batched else len(A)

                    for i in range(n_mat_runs):

                        print(
                            f"row={x}, run={run}, opt={opt_lvl}, "
                            f"{hflag}, batched={batched}, i={i}"
                        )

                        # Construct the HHL solver with matched shot budgets.
                        w = wrapper_HHL_batched(
                            simulator          = "noisy",
                            omega              = omegas if batched else omegas[i],
                            alpha              = alpha,
                            A                  = A if batched else [A[i]],
                            b                  = b_norm,
                            c                  = c_norm,
                            nl2                = nl2,
                            service            = service,
                            transpile          = "qc",
                            flag_real_qc       = 0,
                            backend            = backend,
                            optimization_level = opt_lvl,
                            seed_simulator     = seed_of(
                                dim, n_omegas, x, opt_lvl,
                                hflag, batched, i, run=run
                            ),
                            seed_transpiler    = seed_of(
                                dim, n_omegas, x, opt_lvl,
                                hflag, batched, i
                            ),
                            flag_batched       = batched,
                            flag_hamiltonian   = hflag,
                            n_shots            = shots_per_matrix * (
                                len(A) if batched else 1
                            ),
                            factor_t           = 0.95,
                            print_circuit      = 0,
                        )

                        # Construct and execute the quantum circuit.
                        w.run()

                        # Extract transpiled circuit metrics.
                        qc_t = w.qc_transpiled

                        depth      = qc_t.depth()
                        size       = qc_t.size()
                        num_qubits = qc_t.num_qubits
                        count_ops  = dict(qc_t.count_ops())

                        # Count instructions acting on exactly two qubits.
                        n_2q = sum(
                            1
                            for instruction in qc_t.data
                            if len(instruction.qubits) == 2
                        )

                        # Extract instance-resolved overlap estimates.
                        solutions = w.get_solution(
                            flag_print_solution=False
                        )

                        # Store the results for each represented operator.
                        for r in solutions:

                            tag = base + (
                                f"_s{r['suffix']}"
                                if (batched and r["suffix"])
                                else ""
                            )

                            # Assign distinct labels to unbatched circuits.
                            if not batched:
                                tag = f"{base}_m{i}"

                            # Store estimation metrics.
                            for m in METRICS:
                                rec[f"{m}_{tag}"] = r[KEY.get(m, m)]

                            # Store classical references and shot counts.
                            rec[f"x_c_{tag}"]     = r["x_c"]
                            rec[f"n_hhl_1_{tag}"] = r["n_hhl_1"]
                            rec[f"n_swap0_{tag}"] = r["n_swap0"]

                            # Store circuit metrics.
                            # For batched execution, the same circuit
                            # metrics are assigned to every sweep member.
                            rec[f"depth_{tag}"]      = depth
                            rec[f"size_{tag}"]       = size
                            rec[f"num_qubits_{tag}"] = num_qubits
                            rec[f"count_ops_{tag}"]  = count_ops
                            rec[f"n_2q_{tag}"]       = n_2q

                        # Release potentially large Qiskit and Aer objects.
                        del solutions
                        del qc_t
                        del w
                        gc.collect()

                # Store one record per benchmark instance,
                # repetition, and optimization level.
                rec["walltime_s"] = time.time() - start

                record_store_sim.append(rec)

            # Save the checkpoint after all optimization levels
            # have been evaluated for the current repetition.
            pd.DataFrame(record_store_sim).to_csv(
                checkpoint_file,
                index=False
            )

            completed.add((x, run))

            print(f"Checkpoint saved: row={x}, run={run}")

            end_row = time.time()
            duration_row = end_row - start_row

            print("\n")
            print(
                f"Duration: {duration_row:.1f} s "
                f"= {duration_row/60:.1f} min"
            )

    # Save the complete experimental results.
    results_df = pd.DataFrame(record_store_sim)

    results_df.to_csv(
        checkpoint_file,
        index=False
    )

    # Report the total execution time and output file.
    end_script = time.time()
    duration_script = end_script - start_script

    print("\n")
    print("-------------")
    print("Dim:      ", dim)
    print("n_omegas: ", n_omegas)
    print("\n")
    print("Backend: ", backend)
    print("\n")
    print("File: ", checkpoint_file)
    print("\n")
    print(
        f"Duration: {duration_script:.1f} s "
        f"= {duration_script/60:.1f} min"
    )
    print("\n")