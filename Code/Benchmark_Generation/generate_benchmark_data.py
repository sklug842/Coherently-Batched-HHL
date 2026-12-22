
from pathlib import Path

import numpy as np
import pandas as pd

from generate_benchmark_instances import get_A_b_c


def spectral_kappa(A):
    """Compute the spectral condition number of a Hermitian matrix."""

    eigvals = np.linalg.eigvalsh(A)
    lam_abs = np.abs(eigvals)

    return lam_abs.max() / lam_abs.min()


def generate_hygienic_batch(dim, omegas, alpha, tau, shots_per_matrix, seed):
    """Generate a benchmark instance with a shared right-hand side
    and reference state for a family of shifted operators.

    The normalized classical solutions must simultaneously satisfy
    the amplitude thresholds for all operators in the batch.
    """

    generator = get_A_b_c(rng_seed=seed)
    K = len(omegas)

    try:
        A, x_norm, b_norm, c_norm, y = generator.get_A_x_b_help(
            n_i=dim,
            omegas=np.asarray(omegas),
            alpha=alpha,
            n_shots=shots_per_matrix * K,
            tau=tau,
            amp_floor_b=0.01,
            flag_neg=False,
            amp_floor_c=0.01,
            bounds=[0.3, 0.99]
        )

    except RuntimeError:
        # Mark the benchmark instance as rejected if generation fails.
        return None

    # Compute condition numbers and amplitude thresholds for documentation.
    kappa = np.array([spectral_kappa(A_k) for A_k in A])
    shots_per_A = shots_per_matrix
    a_tau = tau * kappa / np.sqrt(shots_per_A)

    return dict(
        A=A,                              # (K, dim, dim)
        x_norm=x_norm,                    # (K, dim)
        b_norm=b_norm,                    # (dim,)
        c_norm=c_norm,                    # (dim,)
        y=np.asarray(y),                  # (K,)
        kappa=kappa,                      # (K,)
        a_tau=a_tau,                      # (K,)
        x_min=np.abs(x_norm).min(axis=-1), # (K,)
        b_min=b_norm.min(),
        seed=seed
    )


def build_testset_batched(
    dim,
    omegas,
    tau,
    shots_per_matrix,
    n_batches,
    master_seed=42,
    alpha=6.5
):
    """Generate a benchmark dataset for a given configuration.

    Random seeds depend on the master seed, system dimension,
    and benchmark-instance index, independently of the batch size
    and threshold factor.
    """

    K = len(omegas)
    rows = []

    for idx in range(n_batches):

        # Derive a deterministic seed for each benchmark instance.
        seed = int(np.random.SeedSequence(
            [master_seed, dim, idx]
        ).generate_state(1)[0])

        inst = generate_hygienic_batch(
            dim,
            np.asarray(omegas),
            alpha=alpha,
            tau=tau,
            shots_per_matrix=shots_per_matrix,
            seed=seed
        )

        bid = f"dim{dim}_K{K}_b{idx:02d}"

        # Retain rejected instances for diagnostic purposes.
        if inst is None:
            rows.append(dict(
                batch_id=bid,
                dim=dim,
                K=K,
                tau=tau,
                seed=seed,
                rejected=True
            ))
            continue

        # Store the benchmark instance and its reference quantities.
        rows.append(dict(
            batch_id=bid,
            dim=dim,
            K=K,
            tau=tau,
            omegas=np.asarray(omegas),
            alpha=alpha,
            A=inst["A"],
            x_norm=inst["x_norm"],
            b_norm=inst["b_norm"],
            c_norm=inst["c_norm"],
            y=inst["y"],
            kappa=inst["kappa"],
            a_tau=inst["a_tau"],
            x_min=inst["x_min"],
            b_min=inst["b_min"],
            shots_per_matrix=shots_per_matrix,
            seed=seed,
            rejected=False
        ))

    return pd.DataFrame(rows)


if __name__ == "__main__":

    # Output directory relative to the repository root.
    data_dir = Path(__file__).resolve().parents[2] / "Data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Common benchmark parameters.
    shots_per_matrix = 10000
    alpha = 6.5
    n_batches = 10

    # Uniformly spaced negative shifts.
    omegas_4 = np.linspace(-0.5, -2.0, 4)
    omegas_8 = np.linspace(-0.5, -2.0, 8)
    omegas_16 = np.linspace(-0.5, -2.0, 16)

    # Benchmark configuration for noisy simulation and hardware execution.
    df_dim4_omegas4_tau4 = build_testset_batched(
        dim=4,
        omegas=omegas_4,
        tau=4,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim4_omegas4_tau4.to_pickle(
        data_dir / "Testset_dim4_tau4.pkl"
    )

    # Dimension 4: ideal simulation and compiled resource evaluation.

    df_dim4_omegas4_tau2 = build_testset_batched(
        dim=4,
        omegas=omegas_4,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim4_omegas4_tau2.to_pickle(
        data_dir / "Testset_dim4_omegas4_tau2.pkl"
    )

    df_dim4_omegas8_tau2 = build_testset_batched(
        dim=4,
        omegas=omegas_8,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim4_omegas8_tau2.to_pickle(
        data_dir / "Testset_dim4_omegas8_tau2.pkl"
    )

    df_dim4_omegas16_tau2 = build_testset_batched(
        dim=4,
        omegas=omegas_16,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim4_omegas16_tau2.to_pickle(
        data_dir / "Testset_dim4_omegas16_tau2.pkl"
    )

    # Dimension 8: ideal simulation and compiled resource evaluation.

    df_dim8_omegas4_tau2 = build_testset_batched(
        dim=8,
        omegas=omegas_4,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim8_omegas4_tau2.to_pickle(
        data_dir / "Testset_dim8_omegas4_tau2.pkl"
    )

    df_dim8_omegas8_tau2 = build_testset_batched(
        dim=8,
        omegas=omegas_8,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim8_omegas8_tau2.to_pickle(
        data_dir / "Testset_dim8_omegas8_tau2.pkl"
    )

    df_dim8_omegas16_tau2 = build_testset_batched(
        dim=8,
        omegas=omegas_16,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim8_omegas16_tau2.to_pickle(
        data_dir / "Testset_dim8_omegas16_tau2.pkl"
    )

    # Dimension 16: ideal simulation and compiled resource evaluation.

    df_dim16_omegas4_tau2 = build_testset_batched(
        dim=16,
        omegas=omegas_4,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim16_omegas4_tau2.to_pickle(
        data_dir / "Testset_dim16_omegas4_tau2.pkl"
    )

    df_dim16_omegas8_tau2 = build_testset_batched(
        dim=16,
        omegas=omegas_8,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim16_omegas8_tau2.to_pickle(
        data_dir / "Testset_dim16_omegas8_tau2.pkl"
    )

    df_dim16_omegas16_tau2 = build_testset_batched(
        dim=16,
        omegas=omegas_16,
        tau=2,
        shots_per_matrix=shots_per_matrix,
        n_batches=n_batches,
        alpha=alpha
    )

    df_dim16_omegas16_tau2.to_pickle(
        data_dir / "Testset_dim16_omegas16_tau2.pkl"
    )