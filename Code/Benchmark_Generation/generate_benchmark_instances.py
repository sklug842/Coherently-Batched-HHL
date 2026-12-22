
import numpy as np


class get_A_b_c:
    """Generate benchmark instances for the batched HHL experiments."""

    def __init__(self, rng_seed=None):
        """Initialize the random number generator."""
        self.rng = np.random.default_rng(rng_seed)


    def validate_dimension(self, n):
        """Validate that the system dimension is a power of two."""

        if n < 2:
            raise ValueError("n must be >= 2")

        if n & (n - 1) != 0:
            raise ValueError(
                f"n={n} is not a power of two. "
                "The HHL implementation requires n = 2^nb."
            )

        return n


    def cycle_laplacian(self, n, dtype=float):
        """Construct the cycle Laplacian H = 2I - S - S.T."""

        self.validate_dimension(n)

        I = np.eye(n, dtype=dtype)
        S = np.zeros((n, n), dtype=dtype)

        # Construct the cyclic shift matrix.
        for x in range(n):
            S[(x + 1) % n, x] = 1

        return 2 * I - S - S.T


    def shifted_operator(self, H, omega, dtype=None):
        """Construct the shifted operator H - omega * I."""

        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError("H must be square.")

        n = H.shape[0]

        I = np.eye(
            n,
            dtype=dtype if dtype is not None else H.dtype
        )

        return H - omega * I


    def cycle_shifted_laplacian_scaled(
        self,
        n,
        omega,
        alpha,
        dtype=float
    ):
        """Construct the scaled shifted cycle Laplacian."""

        H = self.cycle_laplacian(
            n=n,
            dtype=dtype
        )

        A = self.shifted_operator(
            H=H,
            omega=omega,
            dtype=dtype
        )

        return A / alpha


    def normalized_with_min_amplitude(self, n, m):
        """Generate a normalized vector with minimum amplitude m."""

        if not (0 <= m <= 1 / np.sqrt(n)):
            raise ValueError(
                f"m={m} must satisfy "
                f"0 <= m <= 1/sqrt({n})={1/np.sqrt(n):.6f}"
            )

        # Assign the squared minimum amplitude to every component.
        base = np.full(n, m**2)

        # Determine the remaining probability mass.
        surplus = 1.0 - n * m**2
        surplus = max(surplus, 0.0)

        # Select one component that retains the minimum amplitude.
        min_idx = self.rng.integers(n)

        other_idxs = np.delete(
            np.arange(n),
            min_idx
        )

        s = base.copy()

        # Distribute the remaining probability mass using a
        # Dirichlet distribution with unit concentration parameters.
        if surplus > 0 and len(other_idxs) > 0:

            weights = self.rng.dirichlet(
                np.ones(len(other_idxs))
            )

            s[other_idxs] += surplus * weights

        # Convert probabilities to nonnegative amplitudes.
        return np.sqrt(s)


    def get_x_norm(self, A, b_norm):
        """Compute the normalized classical solution of Ax = b."""

        x = np.linalg.solve(A, b_norm)

        return x / np.linalg.norm(x)


    def check_threshold(self, a, threshold_amp):
        """Check whether all component magnitudes meet the threshold."""

        return np.min(np.abs(a)) >= threshold_amp


    def get_x_b(
        self,
        A,
        thresholds_x,
        amp_floor_b,
        flag_neg,
        max_attempts=100000
    ):
        """Generate a shared right-hand side by rejection sampling.

        The normalized classical solutions must simultaneously
        satisfy the amplitude thresholds for all operators.
        """

        n = A.shape[-1]

        for _ in range(max_attempts):

            # Optionally assign random signs to the amplitudes.
            signs = (
                self.rng.choice([-1, 1], size=n)
                if flag_neg
                else np.ones(n)
            )

            # Generate a candidate normalized right-hand side.
            b_norm = (
                self.normalized_with_min_amplitude(
                    n=n,
                    m=amp_floor_b
                )
                * signs
            )

            # Compute the normalized solution for every operator.
            x_norm = np.array([
                self.get_x_norm(
                    A=A_i,
                    b_norm=b_norm
                )
                for A_i in A
            ])

            # Check the amplitude criterion across the entire sweep.
            valid = all(
                self.check_threshold(
                    x_norm[i],
                    thresholds_x[i]
                )
                for i in range(len(x_norm))
            )

            if valid:
                return x_norm, b_norm

        raise RuntimeError(
            "Unable to generate b satisfying all x thresholds. "
            f"n={n}, thresholds={thresholds_x}"
        )


    def get_c(
        self,
        flag_neg,
        amp_floor_c,
        x_norm,
        bounds,
        max_attempts=100000
    ):
        """Generate a shared reference state by rejection sampling.

        All overlap magnitudes must lie strictly within the
        specified bounds.
        """

        n = x_norm.shape[-1]

        for _ in range(max_attempts):

            # Optionally assign random signs to the amplitudes.
            signs = (
                self.rng.choice([-1, 1], size=n)
                if flag_neg
                else np.ones(n)
            )

            # Generate a candidate normalized reference state.
            c_norm = (
                self.normalized_with_min_amplitude(
                    n=n,
                    m=amp_floor_c
                )
                * signs
            )

            # Compute the classical overlap magnitudes.
            y = np.array([
                abs(np.vdot(xi, c_norm))
                for xi in x_norm
            ])

            # Accept the reference state only if all overlaps
            # satisfy the prescribed bounds.
            if np.all(
                (y > bounds[0]) &
                (y < bounds[1])
            ):
                return c_norm, y

        raise RuntimeError(
            "Unable to generate c satisfying requested overlap bounds. "
            f"n={n}, bounds={bounds}"
        )


    def get_kappa(self, A, tol=1e-12):
        """Compute the spectral condition number of a Hermitian matrix."""

        eig = np.linalg.eigvalsh(A)
        abs_eig = np.abs(eig)

        min_eig = np.min(abs_eig)

        # Treat eigenvalue magnitudes below the tolerance as singular.
        if min_eig < tol:
            return np.inf

        return np.max(abs_eig) / min_eig


    def threshold_for_kappa(self, kappa, n_shots_total, n_A, tau):
        """Compute the condition-number-dependent amplitude threshold."""

        shots_per_A = n_shots_total / n_A

        return tau * kappa / np.sqrt(shots_per_A)


    def get_A_x_b_help(
        self,
        n_i,
        omegas,
        alpha,
        n_shots,
        tau,
        amp_floor_b,
        flag_neg,
        amp_floor_c,
        bounds
    ):
        """Generate a complete benchmark instance.

        Returns
        -------
        A : ndarray
            Family of scaled shifted cycle Laplacians.
        x_norm : ndarray
            Normalized classical solution vectors.
        b_norm : ndarray
            Shared normalized right-hand side.
        c_norm : ndarray
            Shared normalized reference state.
        y : ndarray
            Classical overlap magnitudes.
        """

        n_i = self.validate_dimension(n_i)

        # Construct the operator family.
        A = np.array([
            self.cycle_shifted_laplacian_scaled(
                n=n_i,
                omega=omega,
                alpha=alpha,
                dtype=float
            )
            for omega in omegas
        ])

        # Compute the amplitude threshold for each operator.
        thresholds_x = np.array([
            self.threshold_for_kappa(
                kappa=self.get_kappa(A_i),
                n_shots_total=n_shots,
                n_A=len(A),
                tau=tau
            )
            for A_i in A
        ])

        # Generate the shared right-hand side and classical solutions.
        x_norm, b_norm = self.get_x_b(
            A=A,
            thresholds_x=thresholds_x,
            amp_floor_b=amp_floor_b,
            flag_neg=flag_neg
        )

        # Generate the shared reference state and overlap magnitudes.
        c_norm, y = self.get_c(
            flag_neg=flag_neg,
            amp_floor_c=amp_floor_c,
            x_norm=x_norm,
            bounds=bounds
        )

        return A, x_norm, b_norm, c_norm, y