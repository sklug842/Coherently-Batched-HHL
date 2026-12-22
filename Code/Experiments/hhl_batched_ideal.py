
from pathlib import Path

import pandas as pd
import time
import sys
import hashlib
import datetime
import os
import psutil
import gc


# Define repository paths.
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "Data"
RESULTS_DIR = ROOT_DIR / "Results" / "Ideal"

# Import the HHL implementation.
sys.path.insert(0, str(ROOT_DIR / "Code" / "Implementation"))

from wrapper_hhl_batched import wrapper_HHL_batched


# Monitor the resident memory usage of the current process.
process = psutil.Process(os.getpid())


def print_memory(label=""):
    """Print the resident memory usage in GB."""

    rss_gb = process.memory_info().rss / 1024**3
    print(f"[MEM] {label}: {rss_gb:.3f} GB RSS")


def seed_of(dim, n_om, x, run, hflag, batched, i):
    """Generate a deterministic sampling seed for each execution."""

    return int(hashlib.sha256(
        f"{dim}:{n_om}:{x}:{run}:{hflag}:{batched}:{i}".encode()
    ).hexdigest()[:8], 16)


if __name__ == "__main__":

    start_script = time.time()

    # Read the benchmark configuration from command-line arguments.
    dim = int(sys.argv[1])
    n_omegas = int(sys.argv[2])

    # Load the corresponding benchmark dataset.
    df = pd.read_pickle(
        DATA_DIR / f"Testset_dim{dim}_omegas{n_omegas}_tau2.pkl"
    )

    # Experimental settings.
    n_runs = 10

    METRICS = ["prob0", "overlap_sq", "x_q", "rel_error"]

    # Map output column names to the corresponding wrapper keys.
    KEY = {"rel_error": "rel_err"}

    record_store_sim = []

    # Set the phase-register width for each system dimension.
    if dim == 4:
        nl2 = 4
    if dim == 8:
        nl2 = 6
    if dim == 16:
        nl2 = 8

    # Iterate over all benchmark instances.
    for x in range(len(df)):

        A                = df.loc[x, "A"]
        omegas           = df.loc[x, "omegas"]
        alpha            = df.loc[x, "alpha"]
        b_norm           = df.loc[x, "b_norm"]
        c_norm           = df.loc[x, "c_norm"]
        shots_per_matrix = df.loc[x, "shots_per_matrix"]

        print(f"\nRow {x} / {len(df)-1}: Ideal Simulation + SWAP Test")

        start_row = time.time()

        # Repeat each benchmark instance.
        for run in range(n_runs):

            print_memory(f"row={x}, run={run} START")

            start = time.time()

            rec = {
                "row": x,
                "run": run,
                "dim": dim,
                "K": len(A),
                "nl2": nl2,
                "n_shots_per_matrix": shots_per_matrix
            }

            # Evaluate both Hamiltonian-simulation strategies
            # in batched and unbatched execution modes.
            for hflag, batched in [
                ("shift-sweep", 1),
                ("shift-sweep", 0),
                ("trotter", 1),
                ("trotter", 0)
            ]:

                base = hflag.split("-")[0] + ("_b" if batched else "_u")

                # Batched execution uses one circuit for the entire sweep.
                # Unbatched execution uses one circuit per operator.
                n_mat_runs = 1 if batched else len(A)

                for i in range(n_mat_runs):

                    print_memory(
                        f"before {hflag}, batched={batched}, i={i}"
                    )

                    # Construct the HHL solver with matched total shot budgets.
                    w = wrapper_HHL_batched(
                        simulator        = "ideal",
                        flag_real_qc     = False,
                        omega            = omegas if batched else omegas[i],
                        alpha            = alpha,
                        A                = A if batched else [A[i]],
                        b                = b_norm,
                        c                = c_norm,
                        nl2              = nl2,
                        flag_batched     = batched,
                        flag_hamiltonian = hflag,
                        n_shots          = shots_per_matrix * (len(A) if batched else 1),
                        factor_t         = 0.95,
                        seed_simulator   = seed_of(
                            dim, n_omegas, x, run, hflag, batched, i
                        ),
                        print_circuit    = 0
                    )

                    # Construct and execute the quantum circuit.
                    w.run()

                    print_memory(
                        f"after run {hflag}, batched={batched}, i={i}"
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

                        # Assign distinct labels to unbatched member circuits.
                        if not batched:
                            tag = f"{base}_m{i}"

                        # Store estimation metrics.
                        for m in METRICS:
                            rec[f"{m}_{tag}"] = r[KEY.get(m, m)]

                        # Store classical references and accepted-shot counts.
                        rec[f"x_c_{tag}"] = r["x_c"]
                        rec[f"n_hhl_1_{tag}"] = r["n_hhl_1"]
                        rec[f"n_swap0_{tag}"] = r["n_swap0"]

                    print_memory(
                        f"before GC {hflag}, batched={batched}, i={i}"
                    )

                    # Release potentially large Qiskit and Aer objects.
                    del solutions
                    del w
                    gc.collect()

                    print_memory(
                        f"after GC {hflag}, batched={batched}, i={i}"
                    )

            # Store the complete record for the current repetition.
            rec["walltime_s"] = time.time() - start
            record_store_sim.append(rec)

            end_row = time.time()
            duration_row = end_row - start_row

            print("\n")
            print(
                f"Duration: {duration_row:.1f} s = "
                f"{duration_row/60:.1f} min"
            )

    # Convert the experimental records to a DataFrame.
    results_df = pd.DataFrame(record_store_sim)

    # Generate a timestamped output filename.
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    file_name = f"Results_dim{dim}_omegas{n_omegas}_tau2_{stamp}.csv"

    # Save the experimental results.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        RESULTS_DIR / file_name,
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
    print("File: ", RESULTS_DIR / file_name)
    print("\n")
    print(
        f"Duration: {duration_script:.1f} s = "
        f"{duration_script/60:.1f} min"
    )
    print("\n")