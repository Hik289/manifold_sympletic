"""Classical Hamiltonian systems and flow-map datasets (canonical coordinates x = (q, p)).

Each system provides H(x) and its gradient; trajectories are integrated with DOP853 at tight
tolerances and sampled every h time units.  A dataset is a set of (x_t, x_{t+h}) pairs from
training trajectories plus held-out trajectories for long rollouts.
"""
import numpy as np
from scipy.integrate import solve_ivp


class System:
    name = "base"
    n = 1

    def H(self, x):
        raise NotImplementedError

    def dH(self, x):
        raise NotImplementedError

    def rhs(self, t, x):
        n = self.n
        g = self.dH(x)
        return np.concatenate([g[n:], -g[:n]])  # qdot = dH/dp, pdot = -dH/dq

    def sample_ic(self, rng):
        raise NotImplementedError


class Pendulum(System):
    name, n = "pendulum", 1

    def H(self, x):
        q, p = x[..., 0], x[..., 1]
        return 0.5 * p ** 2 + (1 - np.cos(q))

    def dH(self, x):
        return np.array([np.sin(x[0]), x[1]])

    def sample_ic(self, rng):
        E = rng.uniform(0.2, 1.6)
        q = rng.uniform(-1, 1) * np.arccos(1 - E) * 0.999
        p = np.sign(rng.uniform(-1, 1)) * np.sqrt(max(2 * (E - (1 - np.cos(q))), 0.0))
        return np.array([q, p])


class DoublePendulum(System):
    """m1 = m2 = l1 = l2 = g = 1, canonical momenta."""
    name, n = "double_pendulum", 2

    def H(self, x):
        q1, q2, p1, p2 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        c, s = np.cos(q1 - q2), np.sin(q1 - q2)
        T = (p1 ** 2 + 2 * p2 ** 2 - 2 * p1 * p2 * c) / (2 * (1 + s ** 2))
        return T - 2 * np.cos(q1) - np.cos(q2)

    def dH(self, x):
        q1, q2, p1, p2 = x
        d = q1 - q2
        c, s = np.cos(d), np.sin(d)
        den = 1 + s ** 2
        num = p1 ** 2 + 2 * p2 ** 2 - 2 * p1 * p2 * c
        dT_dd = (2 * p1 * p2 * s) / (2 * den) - num * (2 * s * c) / (2 * den ** 2)
        return np.array([dT_dd + 2 * np.sin(q1), -dT_dd + np.sin(q2),
                         (2 * p1 - 2 * p2 * c) / (2 * den), (4 * p2 - 2 * p1 * c) / (2 * den)])

    def sample_ic(self, rng):
        q = rng.uniform(-0.6, 0.6, 2)
        p = rng.uniform(-0.6, 0.6, 2)
        return np.concatenate([q, p])


class HenonHeiles(System):
    name, n = "henon_heiles", 2

    def H(self, x):
        X, Y, px, py = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        return 0.5 * (px ** 2 + py ** 2) + 0.5 * (X ** 2 + Y ** 2) + X ** 2 * Y - Y ** 3 / 3

    def dH(self, x):
        X, Y, px, py = x
        return np.array([X + 2 * X * Y, Y + X ** 2 - Y ** 2, px, py])

    def sample_ic(self, rng):
        E = rng.uniform(0.02, 0.10)
        while True:
            X, Y = rng.uniform(-0.4, 0.4, 2)
            V = 0.5 * (X ** 2 + Y ** 2) + X ** 2 * Y - Y ** 3 / 3
            if V < E:
                break
        k = np.sqrt(2 * (E - V))
        th = rng.uniform(0, 2 * np.pi)
        return np.array([X, Y, k * np.cos(th), k * np.sin(th)])


class FPUT(System):
    """Fermi-Pasta-Ulam-Tsingou alpha chain with fixed ends, unit masses and springs."""
    name = "fput"

    def __init__(self, n=16, alpha=0.25):
        self.n, self.alpha = n, alpha
        k = np.arange(1, n + 1)
        self.modes = np.sqrt(2.0 / (n + 1)) * np.sin(np.outer(np.arange(1, n + 1), k) * np.pi / (n + 1))
        self.omega = 2 * np.sin(k * np.pi / (2 * (n + 1)))

    def _d(self, q):
        qq = np.concatenate([[0.0], q, [0.0]]) if q.ndim == 1 else \
            np.concatenate([np.zeros(q.shape[:-1] + (1,)), q, np.zeros(q.shape[:-1] + (1,))], -1)
        return qq[..., 1:] - qq[..., :-1]

    def H(self, x):
        n = self.n
        q, p = x[..., :n], x[..., n:]
        d = self._d(q)
        return 0.5 * (p ** 2).sum(-1) + (0.5 * d ** 2 + self.alpha / 3 * d ** 3).sum(-1)

    def dH(self, x):
        n = self.n
        q, p = x[:n], x[n:]
        d = self._d(q)
        f = d + self.alpha * d ** 2  # V'(d)
        return np.concatenate([f[:-1] - f[1:], p])

    def sample_ic(self, rng):
        """Energy placed in the three lowest normal modes with random phases (FPUT-type initial data)."""
        amps = np.zeros(self.n)
        amps[:3] = rng.uniform(0.6, 1.8, 3) * np.array([1.0, 0.5, 0.3])
        ph = rng.uniform(0, 2 * np.pi, self.n)
        Q = amps * np.cos(ph)
        P = -amps * self.omega * np.sin(ph)
        return np.concatenate([self.modes @ Q, self.modes @ P])


class ThreeBody(System):
    """Planar three-body problem, unit masses, G = 1, softened by 1e-3."""
    name, n = "three_body", 6

    def H(self, x):
        q, p = x[..., :6].reshape(x.shape[:-1] + (3, 2)), x[..., 6:]
        V = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                V = V - 1.0 / np.sqrt(((q[..., i, :] - q[..., j, :]) ** 2).sum(-1) + 1e-6)
        return 0.5 * (p ** 2).sum(-1) + V

    def dH(self, x):
        q, p = x[:6].reshape(3, 2), x[6:]
        g = np.zeros((3, 2))
        for i in range(3):
            for j in range(3):
                if i != j:
                    r = q[i] - q[j]
                    g[i] += r / (r @ r + 1e-6) ** 1.5
        return np.concatenate([g.ravel(), p])

    def sample_ic(self, rng):
        """Perturbed figure-eight choreography (Chenciner-Montgomery)."""
        q = np.array([[0.97000436, -0.24308753], [-0.97000436, 0.24308753], [0.0, 0.0]])
        v3 = np.array([-0.93240737, -0.86473146])
        v = np.array([-v3 / 2, -v3 / 2, v3])
        q = q + rng.normal(0, 0.02, q.shape)
        v = v + rng.normal(0, 0.02, v.shape)
        v = v - v.mean(0)
        q = q - q.mean(0)
        return np.concatenate([q.ravel(), v.ravel()])


SYSTEMS = {"pendulum": Pendulum, "double_pendulum": DoublePendulum, "henon_heiles": HenonHeiles,
           "fput": FPUT, "three_body": ThreeBody}


def trajectory(sys_, x0, h, steps):
    ts = np.arange(steps + 1) * h
    sol = solve_ivp(sys_.rhs, (0, ts[-1]), x0, t_eval=ts, method="DOP853", rtol=1e-11, atol=1e-11)
    return sol.y.T


def make_dataset(name, h, n_train_traj, n_test_traj, steps_train, steps_test, gen=0, **kw):
    sys_ = SYSTEMS[name](**kw) if kw else SYSTEMS[name]()
    rng = np.random.default_rng(gen)
    tr_traj = [trajectory(sys_, sys_.sample_ic(rng), h, steps_train) for _ in range(n_train_traj)]
    te_traj = [trajectory(sys_, sys_.sample_ic(rng), h, steps_test) for _ in range(n_test_traj)]
    X = np.concatenate([t[:-1] for t in tr_traj])
    Y = np.concatenate([t[1:] for t in tr_traj])
    return dict(X=X, Y=Y, test_traj=np.stack(te_traj), n=sys_.n, h=h, name=name)


class Lattice(System):
    """One-dimensional Hamiltonian lattice with n sites:
        H = sum_i p_i^2 / (2 m_i) + sum_bonds V(q_{i+1} - q_i) + sum_i U(q_i).
    bond: 'alpha' V(r) = r^2/2 + a r^3/3 (FPUT-alpha), 'beta' V(r) = r^2/2 + b r^4/4 (FPUT-beta),
          'toda' V(r) = exp(-r) + r - 1, 'harmonic' V(r) = r^2/2.
    onsite: None or 'phi4' U(q) = q^2/2 + q^4/4 (Klein-Gordon chain).
    bc: 'fixed' (q_0 = q_{n+1} = 0) or 'periodic'.  Masses log-spaced over mass_ratio (shuffled).
    Initial data are thermal for the harmonic part at temperature T (all normal modes excited).
    """

    def __init__(self, n=16, bond="alpha", coef=0.25, onsite=None, bc="fixed", mass_ratio=1.0, T=0.01, name=None):
        self.n, self.bond, self.coef, self.onsite, self.bc, self.T = n, bond, coef, onsite, bc, T
        self.name = name or f"{bond}{n}"
        rng = np.random.default_rng(1234)
        m = np.exp(np.linspace(-0.5, 0.5, n) * np.log(mass_ratio))
        self.m = m[rng.permutation(n)] if mass_ratio != 1.0 else m
        # quadratic part (Hessian at the origin) for thermal sampling
        D = self._D()
        K = D.T @ D + (np.eye(n) if onsite == "phi4" else 0)
        if bond == "toda":
            K = D.T @ D  # V''(0) = 1 for Toda as well
        if bc == "periodic" and onsite is None:
            K = K + 1e-3 * np.eye(n)  # regularize the zero mode of the periodic chain for sampling
        self.H0 = np.block([[K, np.zeros((n, n))], [np.zeros((n, n)), np.diag(1.0 / self.m)]])

    def _D(self):
        n = self.n
        if self.bc == "fixed":
            D = np.zeros((n + 1, n))
            for i in range(n + 1):
                if i < n:
                    D[i, i] += 1
                if i > 0:
                    D[i, i - 1] -= 1
        else:
            D = np.zeros((n, n))
            for i in range(n):
                D[i, (i + 1) % n] += 1
                D[i, i] -= 1
        return D

    def _V(self, r):
        if self.bond == "alpha":
            return 0.5 * r ** 2 + self.coef / 3 * r ** 3
        if self.bond == "beta":
            return 0.5 * r ** 2 + self.coef / 4 * r ** 4
        if self.bond == "toda":
            return np.exp(-r) + r - 1
        return 0.5 * r ** 2

    def _dV(self, r):
        if self.bond == "alpha":
            return r + self.coef * r ** 2
        if self.bond == "beta":
            return r + self.coef * r ** 3
        if self.bond == "toda":
            return 1 - np.exp(-r)
        return r

    def H(self, x):
        n = self.n
        q, p = x[..., :n], x[..., n:]
        D = self._D()
        r = q @ D.T
        E = 0.5 * (p ** 2 / self.m).sum(-1) + self._V(r).sum(-1)
        if self.onsite == "phi4":
            E = E + (0.5 * q ** 2 + 0.25 * q ** 4).sum(-1)
        return E

    def dH(self, x):
        n = self.n
        q, p = x[:n], x[n:]
        D = self._D()
        gq = D.T @ self._dV(D @ q)
        if self.onsite == "phi4":
            gq = gq + q + q ** 3
        return np.concatenate([gq, p / self.m])

    def sample_ic(self, rng):
        cov = self.T * np.linalg.inv(self.H0)
        x = rng.multivariate_normal(np.zeros(2 * self.n), cov)
        if self.bc == "periodic" and self.onsite is None:
            # remove the translation mode: centre of mass at rest at the origin
            n = self.n
            x[:n] -= x[:n].mean()
            x[n:] -= self.m * (x[n:].sum() / self.m.sum())
        return x


LATTICES = {
    "fput_alpha": dict(n=16, bond="alpha", coef=0.25, T=0.02),
    "fput_beta": dict(n=16, bond="beta", coef=1.0, T=0.02),
    "toda": dict(n=16, bond="toda", bc="periodic", T=0.05),
    "klein_gordon": dict(n=16, bond="harmonic", onsite="phi4", T=0.1),
    "fput_disordered": dict(n=16, bond="alpha", coef=0.25, mass_ratio=100.0, T=0.02),
    # mass-disordered lattices (isotope-type disorder over three and four decades)
    "fput_alpha_m1e3": dict(n=16, bond="alpha", coef=0.25, mass_ratio=1e3, T=0.02),
    "fput_beta_m1e3": dict(n=16, bond="beta", coef=1.0, mass_ratio=1e3, T=0.02),
    "toda_m1e3": dict(n=16, bond="toda", bc="periodic", mass_ratio=1e3, T=0.05),
    "klein_gordon_m1e3": dict(n=16, bond="harmonic", onsite="phi4", mass_ratio=1e3, T=0.1),
    "fput_alpha_m1e4": dict(n=16, bond="alpha", coef=0.25, mass_ratio=1e4, T=0.02),
    "toda_m1e4": dict(n=16, bond="toda", bc="periodic", mass_ratio=1e4, T=0.05),
    "klein_gordon_m1e4": dict(n=16, bond="harmonic", onsite="phi4", mass_ratio=1e4, T=0.1),
}
for _k, _v in LATTICES.items():
    SYSTEMS[_k] = (lambda kw, nm: (lambda **extra: Lattice(name=nm, **{**kw, **extra})))(_v, _k)
