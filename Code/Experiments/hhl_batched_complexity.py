
from pathlib import Path

import pandas as pd
import time
import sys
import hashlib
import datetime
import gc
import json

from qiskit_ibm_runtime import QiskitRuntimeService


# Define repository paths.
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "Data"
RESULTS_DIR = ROOT_DIR / "Results" / "Complexity"

# Import the HHL implementation.
sys.path.insert(0, str(ROOT_DIR / "Code" / "Implementation"))

from wrapper_hhl_batched import wrapper_HHL_batched


def seed_of(dim, n_om, x, run, hflag, batched, i):
    """Generate a deterministic seed from the configuration parameters."""

    return int(hashlib.sha256(
        f"{dim}:{n_om}:{x}:{run}:{hflag}:{batched}:{i}".encode()
    ).hexdigest()[:8], 16)


def flatten(m):
    """Flatten the logical, hardware, and generic circuit metrics
    into a single experimental record.
    """

    d = {}

    for tgt in ("logical", "hw", "gen"):

        mm = m[tgt]

        for k in (
            "depth",
            "size",
            "num_qubits",
            "n_2q",
            "n_qubits_used"
        ):
            d[f"{tgt}_{k}"] = int(mm[k])

        # Serialize operation counts as a JSON string.
        d[f"{tgt}_count_ops"] = json.dumps(mm["count_ops"])

    return d


if __name__ == "__main__":

    # Define the hardware compilation target and threshold factor.
    backend = "ibm_aachen"
    tau = 2

    # Initialize the IBM Quantum Runtime service.
    # Replace the placeholders with your own IBM Quantum credentials.
    service = QiskitRuntimeService(
        channel  = "ibm_cloud",
        instance = "YOUR_INSTANCE",
        token    = "YOUR_API_TOKEN"
    )

    backend_hw = service.backend(backend)

    start_script = time.time()

    # Read the benchmark configuration and checkpoint timestamp.
    dim = int(sys.argv[1])
    n_omegas = int(sys.argv[2])
    stamp = str(sys.argv[3])

    # Load the corresponding benchmark dataset.
    df = pd.read_pickle(
        DATA_DIR / f"Testset_dim{dim}_omegas{n_omegas}_tau2.pkl"
    )

    # Number of compilation repetitions per benchmark instance.
    n_runs = 10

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
            f"Results_Complexity_dim{dim}_"
            f"omegas{n_omegas}_tau2_{stamp}.csv"
        )

        old_results = pd.read_csv(checkpoint_file)
        record_store = old_results.to_dict("records")

        print(f"Resuming from: {checkpoint_file}")
        print(f"Completed records: {len(record_store)}")

    else:

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        checkpoint_file = RESULTS_DIR / (
            f"Results_Complexity_dim{dim}_"
            f"omegas{n_omegas}_tau2_{stamp}.csv"
        )

        record_store = []

        print(f"Starting new run: {checkpoint_file}")

    # Identify previously completed benchmark repetitions.
    completed = {
        (int(r["row"]), int(r["run"]))
        for r in record_store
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

        start_row = time.time()

        # Repeat the compilation procedure for each benchmark instance.
        for run in range(n_runs):

            # Skip previously completed repetitions.
            if (x, run) in completed:

                print(
                    f"Skipping row={x}, run={run}: "
                    "already completed"
                )

                continue

            # Common metadata for all circuit configurations
            # within the current benchmark repetition.
            rec_base = {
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

                # Batched execution uses one circuit for the sweep.
                # Unbatched execution uses one circuit per operator.
                n_mat_runs = 1 if batched else len(A)

                # Evaluate the end-to-end and solver-only protocols.
                for swap_flag in [True, False]:

                    for i in range(n_mat_runs):

                        # Evaluate all four transpiler optimization levels.
                        for opt_lvl in [0, 1, 2, 3]:

                            start = time.time()

                            # Construct the HHL solver.
                            w = wrapper_HHL_batched(
                                A                = A if batched else A[i],
                                omega            = omegas if batched else omegas[i],
                                alpha            = alpha,
                                b                = b_norm,
                                c                = c_norm,
                                nl2              = nl2,
                                flag_batched     = batched,
                                flag_hamiltonian = hflag,
                                flag_swap_test   = swap_flag,
                                seed_transpiler  = seed_of(
                                    dim, n_omegas, x, opt_lvl,
                                    hflag, batched, i
                                ),
                                print_circuit    = 0,
                                factor_t         = 0.95
                            )

                            # Evaluate logical circuit metrics and
                            # compile against both target configurations.
                            #
                            # Hardware target:
                            # Backend-specific basis gates and connectivity.
                            #
                            # Generic target:
                            # Fixed gate basis without a coupling map.
                            m = w.complexity(
                                backend            = backend_hw,
                                optimization_level = opt_lvl,
                                seed_transpiler    = seed_of(
                                    dim, n_omegas, x, opt_lvl,
                                    hflag, batched, i
                                ),
                                basis_gates        = ["rz", "sx", "x", "ecr"]
                            )

                            # Release the circuit and associated objects.
                            del w
                            gc.collect()

                            # Create one record per circuit configuration.
                            rec = {**rec_base}

                            rec.update({
                                "tau": tau,
                                "i": i,
                                "opt": opt_lvl,
                                "protocol": (
                                    "full" if swap_flag else "hhl_only"
                                ),
                                "hflag": hflag,
                                "batched": batched,
                                "walltime_s": time.time() - start
                            })

                            # Store metrics for all three circuit representations.
                            rec.update(flatten(m))

                            record_store.append(rec)

            # Save the checkpoint after all circuit configurations
            # have been evaluated for the current repetition.
            pd.DataFrame(record_store).to_csv(
                checkpoint_file,
                index=False
            )

            completed.add((x, run))

            print(f"Checkpoint saved: row={x}, run={run}")

            end_row = time.time()
            duration_row = end_row - start_row

            print("\n")
            print(
                f"Duration: {duration_row:.1f} s = "
                f"{duration_row/60:.1f} min"
            )

    # Save the complete experimental results.
    results_df = pd.DataFrame(record_store)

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
    print("File: ", checkpoint_file)
    print("\n")
    print(
        f"Duration: {duration_script:.1f} s = "
        f"{duration_script/60:.1f} min"
    )
    print("\n")