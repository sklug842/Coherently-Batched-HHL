# NumPy for numerical arrays, eigenvalues, norms, and general linear algebra utilities
import numpy                  as     np

from   itertools              import product

# Qiskit circuit construction + transpilation utilities
from   qiskit                 import QuantumCircuit, transpile

# Qiskit gate primitives used to build controlled unitaries and multi-controlled rotations/phases
from   qiskit.circuit.library import CPhaseGate, ZGate, RYGate, RXGate, SwapGate, PhaseGate, Diagonal

# Qiskit Aer simulator backend for ideal/noisy simulation
from   qiskit_aer             import AerSimulator

# Noise model construction (typically derived from a hardware backend) for noisy simulation
from qiskit_aer.noise         import NoiseModel

# Qiskit Runtime Sampler primitive (V2) for submitting circuits (particularly for real-hardware execution)
from   qiskit_ibm_runtime     import SamplerV2 as Sampler


# Qiskit implementation of sequential and coherently batched HHL for shifted cycle Laplacians.
class wrapper_HHL_batched():
    def __init__(self                    ,
                 A                = 0    ,  # Single matrix or list of matrices
                 b                = 0    ,
                 c                = 0    ,
                 omega            = 0    ,  # Single shift or list of shifts

                 alpha            = 0    ,
                 nl2              = 8    ,  # Phase-register width

                 simulator        = ""   ,
                 service          = ""   ,
                 backend          = ""   ,
                 transpile        = "sim",
                 optimization_level = None,

                 flag_hamiltonian = ""   , # "trotter" / "shift sweep",
                 n_trotter_steps  = 1    ,
                 seed_transpiler = None,

                 flag_swap_test    = True,

                 flag_print_solution = True,

                 seed_simulator = None,

                 flag_real_qc     = None ,
                 flag_batched     = False,

                 print_circuit    = False,
                 n_shots          = 10000,
                 factor_t         = 0.99 ):

        # Simulator mode selector
        self.simulator          = simulator

        # Ensure A and omega are lists
        if isinstance(A, list):
            self.A_list = A
        elif isinstance(A, np.ndarray) and A.ndim == 3:
            self.A_list = [A[i] for i in range(A.shape[0])]
        elif isinstance(A, np.ndarray) and A.ndim == 2:
            self.A_list = [A]
        else:
            self.A_list = [A]

        if isinstance(omega, list):
            self.omega_list = omega
        elif isinstance(omega, np.ndarray):
            self.omega_list = list(omega)
        else:
            self.omega_list = [omega]

        self.b                  = b
        self.c                  = c
        self.alpha              = alpha
        self.nl2                = nl2

        self.nb                 = 0 # Data-register width inferred in get_params()

        self.service            = service
        self.backend            = backend
        self.transpile          = transpile
        self.flag_real_qc       = flag_real_qc
        self.optimization_level = optimization_level

        self.seed_simulator     = seed_simulator

        self.seed_transpiler    = seed_transpiler

        self.flag_hamiltonian   = flag_hamiltonian
        self.n_trotter_steps    = n_trotter_steps

        self.flag_swap_test     = flag_swap_test

        self.flag_print_solution = flag_print_solution

        self.flag_batched       = flag_batched

        self.print_circuit      = print_circuit
        self.n_shots            = n_shots
        self.factor_t           = factor_t


    def num_index_wires(self):
        if not self.flag_batched:
            return 0

        return int(np.ceil(np.log2(len(self.A_list))))

    def swap_ancilla_wire(self):
        return self.nb + self.nl2 + 1 + self.nb

    def index_wires(self):
        n     = self.num_index_wires()

        if n == 0:
            return []

        offset = self.nb + 1

        start  = self.nb + self.nl2 + 1 + offset

        return list(range(start, start + n))


    def shifted_scaled_eigenvalues(self, n, omega, alpha):
        k = np.arange(n)
        return (2 - 2 * np.cos(2 * np.pi * k / n) - omega) / alpha


    def get_t(self, lambdas):

        # Choose whether to use a 2pi periodicity factor based on whether all eigenvalues are positive
        # (if all eigenvalues are positive, a factor of 2 is used; otherwise 1)
        factor_pi = 2 if np.all(lambdas > 0) else 1

        # Scale evolution time inversely with the maximum eigenvalue magnitude to keep phases within a target range
        return (self.factor_t*factor_pi*np.pi) / np.max(np.abs(lambdas))


    def get_lambda_tilde(self, lmbd, t):

        # Map eigenvalue lambda to the fixed-point phase-estimation representation lambda~ (scaled by 2^nl2)
        # Negative lambda values are wrapped into [0,1) via modulo arithmetic
        if lmbd > 0:
            return ((2**self.nl2)*   lmbd*t)/(2*np.pi)
        else:
            return  (2**self.nl2)*(((lmbd*t)/(2*np.pi)) % 1)


    def get_C(self, lambdas):

        # Choose C from the minimum supplied eigenvalue magnitude.
        return 0.99999999999999999*min(lambdas)


    def get_rotation_angle(self, C, lmbd):

        # Compute the reciprocal-rotation angle 2*arcsin(C/lambda).
        return 2 * np.arcsin(C/lmbd)


    def State_Preparation(self, b, wires):

        # Keep track of sign pattern separately; state amplitudes are prepared from absolute values
        signs = np.sign(b)
        b     = np.abs( b)

        # Ensure wires are in NumPy array form for indexing convenience
        wires = np.array(wires)

        j     = 1

        # First-level amplitude tree:
        # beta_enum / beta_denom defines the first rotation on the most significant qubit
        # beta: enumerator
        beta_enum  = np.sqrt(np.sum([b[(2*j-1)*2**(self.nb-1)+l]**2 for l in range(2**(self.nb-1))]))

        # beta: denominator
        beta_denom = np.sqrt(np.sum([b[(  j-1)*2**(self.nb  )+l]**2 for l in range(2**self.nb    )]))

        # calculate rotation angle for top-level split of probability mass
        if beta_enum == 0:
            beta = 0
        else:
            beta = 2*np.arcsin(beta_enum/beta_denom)

        # Apply the initial Y rotation.
        self.qc.ry(beta, wires[0])

        # Recursively encode amplitudes via a binary-tree of controlled RY rotations
        for s in reversed(range(1, self.nb)):
            for j in reversed(range(1, 2**(self.nb-s)+1)):

                # beta: enumerator for the current subtree
                beta_enum  = np.sqrt(np.sum([b[(2*j-1)*2**(s-1)+l]**2 for l in range(2**(s-1))]))

                # beta: denominator for the current subtree
                beta_denom = np.sqrt(np.sum([b[(  j-1)*2**(s  )+l]**2 for l in range(2**s    )]))

                # calculate conditional rotation angle for this subtree
                if beta_enum == 0:
                    beta   = 0
                else:
                    beta   = 2*np.arcsin(beta_enum/beta_denom)


                # Determine which wires act as controls and which wire is the current target in the tree
                wires          = list(wires)
                control_wires  = wires[: self.nb - s]
                target         = wires[  self.nb - s]

                # Control pattern corresponds to the binary index (j-1) over the control register
                control_values = [int(l) for l in np.binary_repr(num   = j-1      ,
                                                                 width = self.nb-s)]

                # Qiskit: build ctrl_state bitstring matching the control pattern
                control_values = "".join(str(x) for x in control_values)

                # Build an n-controlled RY gate conditioned on the given ctrl_state
                mc_ry          = RYGate(beta).control(num_ctrl_qubits = len(control_wires),
                                                        ctrl_state      = control_values    )

                # Append with Qiskit qubit ordering (controls first, then target)
                self.qc.append(mc_ry, control_wires[::-1] + [target])


        # Apply sign corrections: implement phase flips on basis states corresponding to negative entries in b
        for k, s in enumerate(signs):
            if s < 0:

                # Binary label for the basis state |k> in nb qubits
                bits   = format(k, f"0{self.nb}b")
                target = wires[-1]

                # If LSB is 0, flip target to convert a controlled-Z into the desired pattern on the last qubit
                if bits[-1] == "0":
                    self.qc.x(         target)

                # Controls are all but the last wire; pattern is bits[:-1]
                wires          = list(wires)
                control_wires  = wires[:-1]
                control_values = [int(b) for b in bits[:-1]]

                # Qiskit: build ctrl_state bitstring (pattern of required control qubit values)
                control_values  = "".join(str(v) for v in control_values)

                # Multi-controlled Z (phase flip) gate conditioned on ctrl_state
                mc_z            = ZGate().control(num_ctrl_qubits = len(control_wires),
                                                    ctrl_state      = control_values    )

                # Append (controls first, then target) with the chosen ordering convention
                self.qc.append(mc_z, control_wires[::-1] + [target])

                # Undo the earlier X if it was applied (restore computational basis)
                if bits[-1] == "0":
                    self.qc.x(         target)

        # Separate circuit stages with a barrier.
        self.qc.barrier()


    def Hadamards(self, start):
        # Apply Hadamard gates to the phase-estimation register (length nl2) starting at wire index `start`
        # This creates the uniform superposition required for Quantum Phase Estimation (QPE).
        for i in range(start, start+self.nl2):
            self.qc.h(i)

        # Insert a barrier to visually/structurally separate algorithmic stages in the circuit
        self.qc.barrier()


    def Trotter_Edge(
        self,
        j,
        jp,
        dt,
        qpe_control
    ):
        """
        Controlled implementation of

            exp(i h_j dt)

        with

            h_j = (|j> - |jp>)(<j| - <jp|)

        using a Gray-code reduction to a multi-controlled RX rotation.

        In the selected two-dimensional subspace,

            h_j = I - X

        and therefore

            exp(i h_j dt)
                = exp(i dt) exp(-i X dt)
                = exp(i dt) RX(2 dt).

        No generic UnitaryGate is used.
        """


        # Binary representations of the two computational basis states


        bits_j = list(
            map(int, format(j, f"0{self.nb}b"))
        )

        bits_jp = list(
            map(int, format(jp, f"0{self.nb}b"))
        )


        # Convert from binary-string order to Qiskit wire order
        #
        # format(...) gives:
        #
        #     MSB ... LSB
        #
        # while the data wires are:
        #
        #     q0, q1, ..., q_(nb-1)
        #


        bits_j  = bits_j[::-1]
        bits_jp = bits_jp[::-1]


        # Find qubits on which |j> and |jp> differ


        differing = [
            q
            for q in range(self.nb)
            if bits_j[q] != bits_jp[q]
        ]

        if len(differing) == 0:
            return


        # Select one differing qubit as target.
        #
        # The remaining differing qubits are eliminated through the
        # Gray-code transformation so that the two selected basis states
        # differ only on `target`.


        target = differing[-1]

        gray_controls = differing[:-1]


        # Forward Gray-code transformation


        for q in gray_controls:

            self.qc.cx(
                target,
                q
            )


        # Determine the transformed control pattern


        mapped_bits = bits_j.copy()

        for q in gray_controls:

            mapped_bits[q] ^= mapped_bits[target]


        # All system qubits except the target identify the selected
        # two-dimensional subspace.
        system_controls = [
            q
            for q in range(self.nb)
            if q != target
        ]


        # Controls:
        #
        #     1. QPE qubit
        #     2. all system qubits except target


        control_wires = [
            qpe_control
        ] + system_controls


        # Required logical values of the controls
        control_values = ["1"]

        for q in system_controls:

            control_values.append(
                str(mapped_bits[q])
            )


        control_state = "".join(control_values)


        # Two-level RX rotation
        #
        # In the selected subspace:
        #
        #     exp(i h_j dt)
        #       = exp(i dt) RX(2 dt)
        #
        # First implement RX(2 dt).


        mc_rx = RXGate(
            2 * dt
        ).control(
            num_ctrl_qubits = len(control_wires),
            ctrl_state      = control_state
        )

        self.qc.append(
            mc_rx,
            control_wires[::-1] + [target]
        )


        # Conditional phase exp(i dt)
        #
        # The factor exp(i dt) must multiply BOTH states of the target
        # qubit inside the selected two-dimensional subspace.
        #
        # Hence:
        #
        #     target = 1 : apply PhaseGate(dt) directly
        #     target = 0 : X -> PhaseGate(dt) -> X
        #
        # Together these produce
        #
        #     exp(i dt) I
        #
        # on the selected subspace.


        mc_phase = PhaseGate(
            dt
        ).control(
            num_ctrl_qubits = len(control_wires),
            ctrl_state      = control_state
        )


        # Phase for target = |1>


        self.qc.append(
            mc_phase,
            control_wires[::-1] + [target]
        )


        # Phase for target = |0>


        self.qc.x(target)

        self.qc.append(
            mc_phase,
            control_wires[::-1] + [target]
        )

        self.qc.x(target)


        # Undo Gray-code transformation


        for q in reversed(gray_controls):

            self.qc.cx(
                target,
                q
            )


    def Hamiltonian_Simulation_trotter(
        self,
        t,
        omega=0,
        alpha=1,
        n_trotter_steps=1
    ):
        """
        First-order Lie-Trotter simulation of

            exp(i (H - omega I) t / alpha)

        for the cycle Laplacian

            H = sum_j h_j,

        where

            h_j = (|j> - |j+1>)(<j| - <j+1|).

        The individual edge evolutions are implemented explicitly
        through controlled two-level rotations rather than generic
        UnitaryGate synthesis.
        """

        n = 2**self.nb


        # Controlled Hamiltonian evolution for every QPE power


        for x in range(self.nl2):

            # Evolution time associated with QPE qubit x
            tau = (
                t * (2**x)
            ) / alpha

            # Time step of the first-order product formula
            dt = tau / n_trotter_steps

            # QPE qubit controlling this power of the evolution
            qpe_control = self.nb + x


            # First-order Lie-Trotter product
            #
            # exp(i H tau)
            #
            # approximately
            #
            # [ prod_j exp(i h_j dt) ]^r
            #


            for _ in range(n_trotter_steps):

                for j in range(n):

                    jp = (j + 1) % n


                    self.Trotter_Edge(
                        j           = j,
                        jp          = jp,
                        dt          = dt,
                        qpe_control = qpe_control
                    )


            # Shift contribution
            #
            # exp[-i omega tau]
            #
            # The shift -omega I is a global phase on the system
            # register. Under QPE control it becomes a phase on the
            # corresponding QPE control qubit.


            if omega != 0:

                self.qc.append(
                    PhaseGate(
                        theta=-omega * tau
                    ),
                    [qpe_control]
                )


    def Hamiltonian_Simulation_trotter_inverse(
        self,
        t,
        omega=0,
        alpha=1,
        n_trotter_steps=1
    ):
        """
        Inverse of the first-order Lie-Trotter simulation

            exp(i (H - omega I) t / alpha)

        for the cycle Laplacian

            H = sum_j h_j,

        where

            h_j = (|j> - |j+1>)(<j| - <j+1|).

        The inverse is obtained by:
            1. reversing the QPE-power order,
            2. reversing the Trotter-step order,
            3. reversing the edge-term order,
            4. negating the Trotter time step,
            5. reversing the omega-dependent phase.
        """

        n = 2**self.nb


        # Reverse QPE powers for proper uncomputation


        for x in reversed(range(self.nl2)):

            # Evolution time associated with QPE qubit x
            tau = (
                t * (2**x)
            ) / alpha


            # Time step of the first-order product formula
            dt = tau / n_trotter_steps


            # QPE qubit controlling this power of the evolution
            qpe_control = self.nb + x


            # Inverse shift contribution
            #
            # Forward:
            #
            #     exp(-i omega tau)
            #
            # Inverse:
            #
            #     exp(+i omega tau)


            if omega != 0:

                self.qc.append(
                    PhaseGate(
                        theta=omega * tau
                    ),
                    [qpe_control]
                )


            # Exact inverse of the forward Lie-Trotter circuit
            #
            # Forward:
            #
            # [ prod_{j=0}^{n-1} exp(+i h_j dt) ]^r
            #
            # Inverse:
            #
            # [ prod_{j=n-1}^{0} exp(-i h_j dt) ]^r
            #


            for _ in reversed(range(n_trotter_steps)):

                for j in reversed(range(n)):

                    jp = (j + 1) % n


                    self.Trotter_Edge(
                        j           = j,
                        jp          = jp,
                        dt          = -dt,
                        qpe_control = qpe_control
                    )


    def Hamiltonian_Simulation_shift_sweep_trotter_inverse(self, alpha, t, omega_values, n_trotter_steps=1):
        """Invert the batched Trotter circuit using reversed operations and negative time steps."""
        n = 2**self.nb

        for x in reversed(range(self.nl2)):
            tau         = (t * 2**x) / alpha
            dt          = tau / n_trotter_steps
            qpe_control = self.nb + x

            # Apply inverse multiplexed shift phases.
            if self.flag_batched:
                control_wires = self.index_wires()
                n_idx         = len(control_wires)
                for idx, cv_tuple in enumerate(product([0, 1], repeat=n_idx)):
                    if idx < len(omega_values):
                        phase  = omega_values[idx] * tau      # Reverse the shift phase.
                        cv_str = "".join(str(v) for v in cv_tuple)
                        mc_p   = PhaseGate(theta=phase).control(num_ctrl_qubits = n_idx,
                                                                ctrl_state      = cv_str  )
                        self.qc.append(mc_p, control_wires[::-1] + [qpe_control])
            else:
                self.qc.append(PhaseGate(theta=omega_values[0] * tau), [qpe_control])

            # Invert the shared Trotter product.
            for _ in reversed(range(n_trotter_steps)):
                for j in reversed(range(n)):
                    jp = (j + 1) % n
                    self.Trotter_Edge(j=j, jp=jp, dt=-dt, qpe_control=qpe_control)


    def Hamiltonian_Simulation_structured(self, t, omega=0, alpha=1):
        n          = 2**self.nb
        k          = np.arange(n)
        lambdas    = 4 * np.sin(np.pi * k / n)**2
        data_wires = list(range(self.nb))

        self.QFT(start=0, size=self.nb)

        for x in range(self.nl2):
            tau          = (t * (2**x)) / alpha  # Scale the evolution time by alpha.
            diag_entries = [np.exp(1j * lam * tau) for lam in lambdas]
            diag_gate    = Diagonal(diag_entries)

            control_wires = [self.nb + x]
            ctrl_state = "1"
            c_diag = diag_gate.control(num_ctrl_qubits=len(control_wires), ctrl_state=ctrl_state)
            self.qc.append(c_diag, control_wires[::-1] + data_wires)

            if omega != 0:
                self.qc.append(PhaseGate(theta=-omega * tau), [self.nb + x])

        self.QFT_inverse(start = 0      ,
                         size  = self.nb)

    def Hamiltonian_Simulation_structured_inverse(self, t, omega=0, alpha=1):
        n          = 2**self.nb
        k          = np.arange(n)
        lambdas    = 4 * np.sin(np.pi * k / n)**2
        data_wires = list(range(self.nb))  # Data-register wire indices.

        self.QFT(start=0, size=self.nb)

        # Reverse the loop for proper uncomputation order
        for x in reversed(range(self.nl2)):
            tau = (t * (2**x)) / alpha  # Scale the evolution time by alpha.
            diag_entries = [np.exp(-1j * lam * tau) for lam in lambdas]
            diag_gate = Diagonal(diag_entries)

            control_wires = [self.nb + x]
            ctrl_state = "1"
            c_diag = diag_gate.control(num_ctrl_qubits=len(control_wires), ctrl_state=ctrl_state)
            self.qc.append(c_diag, control_wires[::-1] + data_wires)

            if omega != 0:
                self.qc.append(PhaseGate(theta=omega * tau), [self.nb + x])

        self.QFT_inverse(start=0, size=self.nb)


    def Hamiltonian_Simulation_shift_sweep_structured(self, alpha, t, omega_values):
        """Implement shared Fourier-diagonal evolution and multiplexed shift phases."""
        n          = 2**self.nb
        k          = np.arange(n)
        lambdas    = 4 * np.sin(np.pi * k / n)**2

        data_wires = list(range(self.nb))

        # Apply the shared Fourier transformation.
        self.QFT(start=0, size=self.nb)

        for x in range(self.nl2):
            tau = (t * 2**x) / alpha

            # Construct the shared diagonal evolution.
            diag_entries = [np.exp(1j * lam * tau) for lam in lambdas]
            diag_gate = Diagonal(diag_entries)
            c_diag    = diag_gate.control(num_ctrl_qubits=1, ctrl_state="1")
            self.qc.append(c_diag, [self.nb + x] + data_wires)

            # Apply multiplexed shift phases.
            if self.flag_batched:
                control_wires = self.index_wires()
                n_idx = len(control_wires)
                # Dynamically generate all control value combinations
                for idx, cv_tuple in enumerate(product([0, 1], repeat=n_idx)):
                    if idx < len(omega_values):
                        phase = -omega_values[idx] * tau
                        cv_str = "".join(str(v) for v in cv_tuple)
                        mc_p = PhaseGate(theta=phase).control(num_ctrl_qubits=n_idx, ctrl_state=cv_str)
                        self.qc.append(mc_p, control_wires[::-1] + [self.nb + x])
            else:
                phase = -omega_values[0] * tau
                self.qc.append(PhaseGate(theta=phase), [self.nb + x])

        # Undo the Fourier transformation.
        self.QFT_inverse(start=0, size=self.nb)


    def Hamiltonian_Simulation_shift_sweep_trotter(self, alpha, t, omega_values, n_trotter_steps=1):
        """
        Batched shift-sweep using a shared first-order Lie-Trotter product
        and multiplexed shift phases.
        """
        n = 2**self.nb

        for x in range(self.nl2):
            tau         = (t * 2**x) / alpha
            dt          = tau / n_trotter_steps
            qpe_control = self.nb + x

            # Apply the shared Trotter evolution.
            for _ in range(n_trotter_steps):
                for j in range(n):
                    jp = (j + 1) % n
                    self.Trotter_Edge(j=j, jp=jp, dt=dt, qpe_control=qpe_control)

            # Apply shift phases conditioned on the index register.
            if self.flag_batched:
                control_wires = self.index_wires()
                n_idx         = len(control_wires)
                for idx, cv_tuple in enumerate(product([0, 1], repeat=n_idx)):
                    if idx < len(omega_values):
                        phase  = -omega_values[idx] * tau
                        cv_str = "".join(str(v) for v in cv_tuple)
                        mc_p   = PhaseGate(theta=phase).control(num_ctrl_qubits = n_idx,
                                                                ctrl_state      = cv_str  )
                        self.qc.append(mc_p, control_wires[::-1] + [qpe_control])
            else:
                phase = -omega_values[0] * tau
                self.qc.append(PhaseGate(theta=phase), [qpe_control])


    def Hamiltonian_Simulation_shift_sweep_structured_inverse(self, alpha, t, omega_values):
        """
        Inverse shift-sweep for uncomputation.
        """
        n          = 2**self.nb
        k          = np.arange(n)
        lambdas    = 4 * np.sin(np.pi * k / n)**2

        data_wires = list(range(self.nb))

        # Apply the Fourier transformation.
        self.QFT(start=0, size=self.nb)

        # Reverse the loop for proper uncomputation order
        for x in reversed(range(self.nl2)):
            tau = (t * 2**x) / alpha

            # Construct the inverse diagonal evolution.
            diag_entries = [np.exp(-1j * lam * tau) for lam in lambdas]
            diag_gate    = Diagonal(diag_entries)
            c_diag       = diag_gate.control(num_ctrl_qubits=1, ctrl_state="1")
            self.qc.append(c_diag, [self.nb + x] + data_wires)

            # Apply inverse multiplexed shift phases.
            if self.flag_batched:
                control_wires = self.index_wires()
                n_idx = len(control_wires)
                for idx, cv_tuple in enumerate(product([0, 1], repeat=n_idx)):
                    if idx < len(omega_values):
                        phase = omega_values[idx] * tau
                        cv_str = "".join(str(v) for v in cv_tuple)
                        mc_p = PhaseGate(theta=phase).control(num_ctrl_qubits=n_idx, ctrl_state=cv_str)
                        self.qc.append(mc_p, control_wires[::-1] + [self.nb + x])

            else:
                phase = omega_values[0] * tau  # Reverse the shift phase.
                self.qc.append(PhaseGate(theta=phase), [self.nb + x])

        # Undo the Fourier transformation.
        self.QFT_inverse(start=0, size=self.nb)


    def QFT(self, start, size=None):
        size = size if size is not None else self.nl2
        for k in range(start, start+size, +1):
            self.qc.h(k)
            for j in range(k+1, start+size, +1):
                wires = [j, k]
                phi = np.pi / (2**((j-k)))
                self.qc.append(CPhaseGate(theta=phi), wires)
            self.qc.barrier()

    def QFT_inverse(self, start, size=None):
        size = size if size is not None else self.nl2
        for k in reversed(range(start, start+size, +1)):
            for j in reversed(range(k+1, start+size, +1)):
                wires = [j, k]
                phi = -np.pi / (2**(j-k))
                self.qc.append(CPhaseGate(theta=phi), wires)
            self.qc.h(k)
            self.qc.barrier()


    def Controlled_RY(self, lambdas_tilde, rotation_angles, control_values):

        # Target wire for the ancilla rotation
        wires = self.nb + self.nl2

        # Control wires: phase register + dynamic index wires
        control_wires = list(range(self.nb, self.nb + self.nl2)) + self.index_wires()

        def safe_binary_str(val, nl2):
            """Encode a valid phase bin as a fixed-width binary string."""
            if val < 0 or val >= (2 ** nl2):
                return None
            return format(val, f'0{nl2}b')

        def cry_cz(control_wires, control_values, rotation_angle, target):
            angle = abs(rotation_angle)
            mc_ry = RYGate(angle).control(
                num_ctrl_qubits=len(control_wires),
                ctrl_state=control_values
            )
            self.qc.append(mc_ry, control_wires[::-1] + [target])

            if rotation_angle < 0:
                mc_z = ZGate().control(
                    num_ctrl_qubits=len(control_wires),
                    ctrl_state=control_values
                )
                self.qc.append(mc_z, control_wires[::-1] + [target])

        for x in range(len(lambdas_tilde)):
            lambda_temp = int(np.round(lambdas_tilde[x]))

            # Select four neighboring phase bins.
            neighbor_vals = [lambda_temp - 1, lambda_temp, lambda_temp + 1, lambda_temp + 2]

            for val in neighbor_vals:
                bstr = safe_binary_str(val, self.nl2)
                if bstr is None:
                    continue  # Skip bins outside the representable range.

                # Append index control values in batched mode.
                if self.flag_batched:
                    idx_str = "".join(map(str, control_values))
                    full_ctrl = bstr + idx_str
                else:
                    full_ctrl = bstr

                cry_cz(
                    control_wires=control_wires,
                    control_values=full_ctrl,
                    rotation_angle=rotation_angles[x],
                    target=wires
                )

            self.qc.barrier()


    def swap_test(self):

        anc_swap = self.swap_ancilla_wire()
        ctrl_hhl = self.nb + self.nl2

        self.qc.h(anc_swap)

        for i in range(self.nb):

            mc_swap = SwapGate().control(
                num_ctrl_qubits = 2,
                ctrl_state      = "11"
            )

            self.qc.append(
                mc_swap,
                [
                    ctrl_hhl,
                    anc_swap,
                    i,
                    self.nb + self.nl2 + 1 + i
                ]
            )

        self.qc.h(anc_swap)

        self.qc.barrier()


    def get_params(self):
        # Infer nb dynamically based on vector b or matrix size
        if isinstance(self.b, (list, np.ndarray)) and len(self.b) > 0:
            self.nb = int(np.log2(len(self.b)))

        elif len(self.A_list) > 0 and isinstance(self.A_list[0], (list, np.ndarray)):
            self.nb = int(np.log2(self.A_list[0].shape[0]))

        else:
            raise ValueError("Cannot infer nb. Provide valid b or A.")


        def check_complex(b, text):
            if np.all(np.isreal(b)) == False:
                print("At least one element has a non-zero imaginary part in " + text + ".")
                return True

            return False


        if check_complex(self.b, "b"):
            return None

        # Normalize b
        self.b_norm_factor = np.linalg.norm(x=self.b)
        self.b_norm        = self.b / self.b_norm_factor

        # Normalize c SWAP test
        self.c_norm_factor = np.linalg.norm(x=self.c)
        self.c_norm        = self.c / self.c_norm_factor


        # FIRST PASS:
        # Determine spectra, matrix scaling and individual candidate t-values


        lambdas_list    = []
        t_list          = []

        for i in range(len(self.A_list)):

            omi = self.omega_list[i]


            # Eigenvalues


            lambdas = self.shifted_scaled_eigenvalues(
                n     = 2**self.nb,
                omega = omi,
                alpha = self.alpha
            )

            lambdas = np.unique(np.round(lambdas, 12))


            # Candidate Hamiltonian-simulation time for this matrix


            t = self.get_t(lambdas=lambdas)


            # Store first-pass quantities
            lambdas_list.append(lambdas)
            t_list.append(t)


        # Choose common t for coherent batching


        if self.flag_batched:

            t_common = min(t_list)

            self.t_list = [t_common] * len(t_list)

        else:

            self.t_list = t_list


        # SECOND PASS:
        # Now compute everything that depends on the FINAL t


        self.lambdas_tilde_list   = []
        self.rotation_angles_list = []
        self.x_c_list             = []


        for i, lambdas in enumerate(lambdas_list):

            t = self.t_list[i]


            # QPE representation lambda_tilde
            # IMPORTANT: uses final/common t


            lambdas_tilde = [
                self.get_lambda_tilde(
                    lmbd = lmbd,
                    t    = t
                )
                for lmbd in lambdas
            ]


            # HHL controlled rotations


            C = self.get_C(
                lambdas=np.abs(lambdas)
            )


            rotation_angles = [
                self.get_rotation_angle(
                    C,
                    lmbd
                )
                for lmbd in lambdas
            ]


            # Classical reference solution


            x_c = self.get_solution_classic(
                self.A_list[i],
                self.b_norm
            )


            # Store second-pass quantities
            self.lambdas_tilde_list.append(lambdas_tilde)
            self.rotation_angles_list.append(rotation_angles)
            self.x_c_list.append(x_c)


        # Retain the distinct spectra.
        self.lambdas_list   = lambdas_list


    def get_counts(self, get_circuit=False):

        # Populate all derived parameters (normalizations, eigenvalues, t, angles, reference solution)
        self.get_params()

        # Allocate data, phase, rotation ancilla, reference, SWAP ancilla, and index registers.
        wires_circuit = (
                        self.nb
                        + self.nl2
                        + 1
                        + self.nb + 1
                        + self.num_index_wires()
                    )

        # Measure the rotation ancilla, optional SWAP ancilla, and index register.
        self.wires_measurement = (
            [self.nb + self.nl2, self.swap_ancilla_wire()] if self.flag_swap_test
            else [self.nb + self.nl2]
        ) + self.index_wires()

        def qnode_help():

            if self.flag_batched:
                for w in self.index_wires():
                    self.qc.h(w)

            # Prepare |b> on the system register
            self.State_Preparation(b     = self.b_norm   ,
                                   wires = range(self.nb))

            # Create uniform superposition on the phase register (QPE initialization)
            self.Hadamards(start = self.nb)

            if self.flag_batched:

                if self.flag_hamiltonian == "shift-sweep":

                    self.Hamiltonian_Simulation_shift_sweep_structured(
                        alpha        = self.alpha,
                        t            = self.t_list[0],
                        omega_values = self.omega_list
                    )

                elif self.flag_hamiltonian == "trotter":

                    self.Hamiltonian_Simulation_shift_sweep_trotter(
                        alpha           = self.alpha,
                        t               = self.t_list[0],
                        omega_values    = self.omega_list,
                        n_trotter_steps = self.n_trotter_steps
                    )

                else:
                    raise ValueError(
                        f"Unknown Hamiltonian simulation method: {self.flag_hamiltonian}"
                    )

            else:

                if self.flag_hamiltonian == "shift-sweep":

                    self.Hamiltonian_Simulation_structured(
                        t     = self.t_list[0],
                        omega = self.omega_list[0],
                        alpha = self.alpha
                    )

                elif self.flag_hamiltonian == "trotter":

                    self.Hamiltonian_Simulation_trotter(
                        t               = self.t_list[0],
                        omega           = self.omega_list[0],
                        alpha           = self.alpha,
                        n_trotter_steps = self.n_trotter_steps
                    )


            # Apply inverse QFT to convert accumulated phases into computational basis
            self.QFT_inverse(start = self.nb)

            # Apply eigenvalue-dependent controlled rotations on the ancilla
            n_batches = len(self.A_list) if self.flag_batched else 1
            for i in range(n_batches):
                if self.flag_batched:
                    cv = format(i, f'0{self.num_index_wires()}b')
                    cv_list = [int(x) for x in cv]
                else:
                    cv_list = []

                self.Controlled_RY(
                    lambdas_tilde=self.lambdas_tilde_list[i],
                    rotation_angles=self.rotation_angles_list[i],
                    control_values=cv_list
                )

            # Reapply QFT and inverse Hamiltonian simulation to uncompute the phase register
            self.QFT(start = self.nb)

            if self.flag_batched:

                if self.flag_hamiltonian == "shift-sweep":

                    self.Hamiltonian_Simulation_shift_sweep_structured_inverse(
                        alpha        = self.alpha,
                        t            = self.t_list[0],
                        omega_values = self.omega_list
                    )

                elif self.flag_hamiltonian == "trotter":

                    self.Hamiltonian_Simulation_shift_sweep_trotter_inverse(
                        alpha           = self.alpha,
                        t               = self.t_list[0],
                        omega_values    = self.omega_list,
                        n_trotter_steps = self.n_trotter_steps
                    )

                else:
                    raise ValueError(
                        f"Unknown Hamiltonian simulation method: {self.flag_hamiltonian}"
                    )

            else:

                if self.flag_hamiltonian == "shift-sweep":

                    self.Hamiltonian_Simulation_structured_inverse(
                        t     = self.t_list[0],
                        omega = self.omega_list[0],
                        alpha = self.alpha
                    )

                elif self.flag_hamiltonian == "trotter":

                    self.Hamiltonian_Simulation_trotter_inverse(
                        t               = self.t_list[0],
                        omega           = self.omega_list[0],
                        alpha           = self.alpha,
                        n_trotter_steps = self.n_trotter_steps
                    )


            # Final Hadamards to complete the uncomputation of the phase register
            self.Hadamards(start = self.nb)

            if self.flag_swap_test:
                # Prepare the shared reference state.
                self.State_Preparation(b     = self.c_norm,
                                       wires = range(self.nb + self.nl2 + 1, self.nb + self.nl2 + 1 + self.nb))
                self.swap_test()


        # Allocate quantum and classical registers.
        self.qc = QuantumCircuit(wires_circuit         ,
                                 len(self.wires_measurement))

        # Populate self.qc by running the shared circuit-construction routine
        qnode_help()

        # Reverse measurement wires to match the count-string convention.
        self.qc.measure(self.wires_measurement[::-1], range(len(self.wires_measurement)))

        if get_circuit:
            return None

        # Select hardware, device-calibrated simulation, or ideal simulation.

        if self.flag_real_qc:

            if not self.service or not self.backend:
                raise ValueError(
                    "flag_real_qc=True requires service=... (QiskitRuntimeService) "
                    "and backend=... (backend name)."
                )

            backend_hw     = self.service.backend(name=self.backend)
            backend        = backend_hw
            self.transpile = "qc"

        elif self.simulator == "noisy":

            if not self.service or not self.backend:
                raise ValueError(
                    "simulator='noisy' requires service=... (QiskitRuntimeService) "
                    "and backend=... (backend name)."
                )

            backend_hw    = self.service.backend(name=self.backend)
            noise_model   = NoiseModel.from_backend(backend_hw)

            # Aer configured to mirror topology, basis gates and calibration noise
            sim           = AerSimulator.from_backend(backend=backend_hw,
                                                      noise_model=noise_model)
            backend       = sim
            self.transpile = "sim"

        elif self.simulator == "ideal":

            sim           = AerSimulator(method="statevector")
            backend       = sim
            self.transpile = "sim"

        else:
            raise ValueError(
                f"Unknown simulator '{self.simulator}' - use 'ideal' or 'noisy'"
            )


        # Transpile against the selected backend.
        # optimization_level=None falls back to 0 (legacy behavior of all
        # validated runs); set 2-3 explicitly for hardware depth estimates.
        opt = self.optimization_level if self.optimization_level is not None else 0


        # Transpile using the selected optimization level.
        self.qc_transpiled = transpile(self.qc                     ,
                                       backend            = backend,
                                       optimization_level = opt    ,
                                       seed_transpiler    = self.seed_transpiler)

        # Optionally draw the logical circuit.
        if self.print_circuit:

            from IPython.display import display

            display(self.qc.draw(output="mpl", scale=0.4, fold=-1))


        if self.flag_real_qc:

            # Use Qiskit Runtime Sampler to submit the circuit to real hardware
            sampler     = Sampler(mode = backend_hw)

            # Submit job with explicit shot count
            job         = sampler.run([self.qc_transpiled], shots = self.n_shots)

            # Retrieve results and convert to counts
            result      = job.result()

            self.counts = result[0].join_data().get_counts()

        elif not self.flag_real_qc:

            # Execute on the Aer simulator backend and extract counts
            job         = sim.run(self.qc_transpiled, shots = self.n_shots,
                                   seed_simulator=self.seed_simulator)
            self.counts = job.result().get_counts()

            num_bits       = len(self.wires_measurement)
            all_bitstrings = [''.join(bits) for bits in product('01', repeat=num_bits)]
            self.counts    = {b: self.counts.get(b, 0) for b in all_bitstrings}


    def get_solution_classic(self, A, b):

        # Compute the classical reference solution.
        A_inv = np.linalg.inv(A)
        x_c   = np.dot(A_inv, b)

        # Normalize the classical solution vector.
        x_c_norm_factor = np.linalg.norm(x = x_c)

        x_norm          = x_c / x_c_norm_factor

        x_c             = abs(np.vdot(x_norm, self.c_norm))

        return x_c


    def get_solution(self, flag_print_solution=None):
        """Collect post-selected batched-HHL solutions from self.counts.

        Printing is controlled by flag_print_solution (None -> constructor flag).
        Every print is prefixed with the run mode ([batched]/[non-batched]) and a
        normalized suffix ('-' if empty), so batched suffix lines and unbatched
        matrix lines stay distinguishable in logs.
        Returns one dict per batch so results can be saved for evaluation.

        Returns
        -------
        list[dict]
            Keys: suffix, x_c, n_hhl_1, n_swap0, prob0, overlap_sq, x_q, rel_err.
            If no shots are accepted, prob0/overlap_sq/x_q/rel_err are np.nan.
        """
        # None -> fallback to constructor attribute
        # (same pattern as optimization_level=None -> 0)
        if flag_print_solution is None:
            flag_print_solution = getattr(self, "flag_print_solution", False)

        # Run mode for print labels (fixed once; suffix alone is ambiguous
        # for non-batched runs, which pass an empty suffix "")
        mode = "batched" if self.flag_batched else "non-batched"

        # Precompute bitstring positions (outside the loop for efficiency).
        # Because measure(wires_measurement[::-1], ...) cancels Qiskit's endianness,
        # bitstring[i] directly corresponds to wires_measurement[i].
        hhl_idx      = self.wires_measurement.index(self.nb + self.nl2)
        swap_idx     = self.wires_measurement.index(self.swap_ancilla_wire())
        num_idx_bits = self.num_index_wires()
        n_meas       = len(self.wires_measurement)

        # Index wires are the last elements in wires_measurement, so they occupy
        # the last `num_idx_bits` characters of the bitstring.
        idx_start = n_meas - num_idx_bits

        solutions = []

        def collect_solution(suffix, x_c):
            n_hhl_1              = 0
            n_swap_0_given_hhl_1 = 0

            for bitstring, count in self.counts.items():
                # A. Post-selection: HHL ancilla must be '1'
                if bitstring[hhl_idx] == '1':
                    # B. Batch filter: index wires must match the suffix
                    if num_idx_bits == 0 or bitstring[idx_start:] == suffix:
                        n_hhl_1 += count
                        # C. Swap test: swap ancilla must be '0'
                        if bitstring[swap_idx] == '0':
                            n_swap_0_given_hhl_1 += count

            result = {
                "suffix":     suffix,
                "x_c":        x_c,
                "n_hhl_1":    n_hhl_1,
                "n_swap0":    n_swap_0_given_hhl_1,
                "prob0":      np.nan,
                "overlap_sq": np.nan,
                "x_q":        np.nan,
                "rel_err":    np.nan,
            }

            if n_hhl_1 == 0:
                if flag_print_solution:
                    print(f"[{mode}] suffix='{suffix or '-'}': No accepted shots.")
            else:
                # Swap Test: Prob(0) = 1/2 + 1/2 * |overlap|^2
                #   => |overlap|^2 = 2 * Prob(0) - 1
                #   => x_quantum = sqrt(|overlap|^2)
                prob0      = n_swap_0_given_hhl_1 / n_hhl_1
                overlap_sq = 2 * prob0 - 1
                x_q        = np.sqrt(max(0.0, overlap_sq))
                if x_c != 0:
                    rel_err = abs(x_q - x_c) / abs(x_c)
                else:
                    rel_err = 0.0 if x_q == 0 else np.inf

                result.update(prob0=prob0, overlap_sq=overlap_sq, x_q=x_q, rel_err=rel_err)

                if flag_print_solution:
                    print(f"[{mode}] suffix='{suffix or '-'}': "
                          f"x_classic={x_c:.4f}, "
                          f"x_quantum={x_q:.4f}, rel_err={rel_err:.4f}")

            solutions.append(result)

        n_batches = len(self.A_list) if self.flag_batched else 1
        for i in range(n_batches):
            suffix = format(i, f"0{num_idx_bits}b") if self.flag_batched else ""
            collect_solution(suffix, self.x_c_list[i])

        return solutions


    def run(self):
        # Execute the full workflow: parameter setup, circuit build, execution, and count extraction
        self.get_counts()


        # Return the constructed logical circuit.
        return self.qc


    @staticmethod
    def _metrics(qc):
        ops    = dict(qc.count_ops())
        n_2q   = sum(1 for inst in qc.data if len(inst.qubits) == 2)   # Count instructions acting on exactly two qubits.
        n_used = len({q for inst in qc.data for q in inst.qubits})
        return {"depth": qc.depth(), "size": qc.size(), "num_qubits": qc.num_qubits,
                "n_qubits_used": n_used, "n_2q": n_2q, "count_ops": ops}


    def complexity(self, backend            = None,     # None selects logical metrics only.
                         optimization_level = None,     # None defaults to optimization level zero.
                         seed_transpiler    = None,
                         basis_gates        = None):    # Generic basis without a coupling map.

        self.get_counts(get_circuit=True)

        opt  = optimization_level if optimization_level is not None else 0

        out  = {"logical": self._metrics(self.qc)}          # Always include logical metrics.


        if backend is not None:
            qc_t = transpile(circuits           = self.qc        ,
                             backend            = backend        ,
                             optimization_level = opt            ,
                             seed_transpiler    = seed_transpiler)

            out["hw"]                         = self._metrics(qc_t)

        if basis_gates is not None:

            qc_g = transpile(circuits           = self.qc        ,
                             basis_gates        = basis_gates    ,
                             optimization_level = opt            ,
                             seed_transpiler    = seed_transpiler)

            out["gen"]                         = self._metrics(qc_g)

        return out