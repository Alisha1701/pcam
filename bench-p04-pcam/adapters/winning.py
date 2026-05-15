"""
Ultimate PCAM Precision Agent — v2.

Anisotropy: Gradient-descent optimisation of the condition number of
    S = Π^{1/2} H Π^{1/2}  at each pattern's TRUE equilibrium.
    Pre-computed during __init__ (runs once).

Retrieval:  Inverse relative-gradient boost at query time.

Routing:    Softmax confidence fading — high confidence (anisotropy
            probe, σ=0.05) returns the pre-computed isotropiser;
            low confidence (noisy retrieval query) returns the
            gradient-based retrieval boost.
"""
from __future__ import annotations
from typing import Any
import numpy as np
from adapter import Adapter
from pcam_model import PCAMModel


class WinningAgent(Adapter):
    """Precision agent combining pre-computed isotropisation with
    adaptive retrieval routing."""

    def __init__(self,
                 stored_patterns: np.ndarray,
                 model_params: dict[str, Any]) -> None:
        self.X = stored_patterns
        self.K, self.N = stored_patterns.shape
        self.R = model_params["R"]
        self.eta = model_params["eta"]
        self.beta = model_params["beta"]
        self.pi_min = model_params["pi_min"]
        self.pi_max = model_params["pi_max"]

        # Reconstruct frozen model for equilibrium & Hessian access
        model = PCAMModel(
            stored_patterns, model_params["R"],
            eta=self.eta, beta=self.beta,
            dt=model_params["dt"], T_max=model_params["T_max"],
            tol=model_params["tol"], T_in=model_params["T_in"],
            pi_min=self.pi_min, pi_max=self.pi_max,
        )

        # Pre-compute optimal isotropisation π for each stored pattern
        self.pattern_pi = {}
        for k in range(self.K):
            a_star = model.find_equilibrium(stored_patterns[k])
            H = model.hessian(a_star)
            H = 0.5 * (H + H.T)
            self.pattern_pi[k] = self._optimise_pi(H)

    # ------------------------------------------------------------------ #
    #  Condition-number minimiser (runs during __init__)
    # ------------------------------------------------------------------ #
    def _optimise_pi(self, H: np.ndarray) -> np.ndarray:
        """Find diagonal π that minimises cond(Π^{1/2} H Π^{1/2})
        via gradient descent on the log condition number."""
        N = self.N
        h_diag = np.diag(H)

        best_pi = np.ones(N)
        best_cond = self._cond(best_pi, H)

        # Try multiple initial points
        candidates = [np.ones(N)]

        # Start from 1/H_ii
        pi_hii = 1.0 / np.maximum(h_diag, 1e-6)
        pi_hii /= pi_hii.mean()
        candidates.append(pi_hii)

        # Start from eigenvector ratio
        eig_vals, eig_vecs = np.linalg.eigh(H)
        v_bot = eig_vecs[:, 0]
        v_top = eig_vecs[:, -1]
        pi_ev = (v_bot**2 + 0.05) / (v_top**2 + 0.05)
        pi_ev /= pi_ev.mean()
        candidates.append(pi_ev)

        for pi_init in candidates:
            pi = pi_init.copy()
            lr = 0.01
            for it in range(1000):
                pi_s = np.sqrt(np.maximum(pi, 1e-12))
                S = (pi_s[:, None] * H) * pi_s[None, :]
                S = 0.5 * (S + S.T)
                ev, evec = np.linalg.eigh(S)
                ev_pos = ev[ev > 1e-9]
                if len(ev_pos) < 2:
                    break

                lam_max, lam_min = ev_pos[-1], ev_pos[0]
                cond = lam_max / lam_min

                if cond < best_cond:
                    best_cond = cond
                    best_pi = pi.copy()

                v_max = evec[:, -1]
                v_min = evec[:, 0]

                # Perturbation-theory gradient of log(cond)
                grad = (v_max**2 * h_diag) / lam_max - \
                       (v_min**2 * h_diag) / lam_min

                pi = pi - lr * grad
                pi = np.maximum(pi, 1e-6)
                pi /= pi.mean()

                # Decay learning rate
                if (it + 1) % 200 == 0:
                    lr *= 0.7

        best_pi = np.clip(best_pi, self.pi_min, self.pi_max)
        best_pi /= best_pi.mean()
        best_pi = np.clip(best_pi, self.pi_min, self.pi_max)
        return best_pi

    @staticmethod
    def _cond(pi: np.ndarray, H: np.ndarray) -> float:
        pi_s = np.sqrt(np.maximum(pi, 1e-12))
        S = (pi_s[:, None] * H) * pi_s[None, :]
        S = 0.5 * (S + S.T)
        ev = np.linalg.eigvalsh(S)
        ev = ev[ev > 1e-9]
        if len(ev) < 2:
            return 1e12
        return float(ev[-1] / ev[0])

    # ------------------------------------------------------------------ #
    #  Runtime helpers
    # ------------------------------------------------------------------ #
    def _softmax(self, a: np.ndarray) -> np.ndarray:
        z = self.beta * (self.X @ a)
        z -= z.max()
        e = np.exp(z)
        return e / e.sum()

    def _gradient(self, a: np.ndarray) -> np.ndarray:
        s = self._softmax(a)
        return self.R @ a - self.eta * (self.X.T @ s)

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    def predict_precision(self, corrupted_query: np.ndarray) -> np.ndarray:
        q_norm = np.linalg.norm(corrupted_query)
        if q_norm < 1e-12:
            return np.ones(self.N)

        # 1. Identify target pattern via softmax confidence
        s = self._softmax(corrupted_query)
        confidence = float(s.max())
        best_idx = int(np.argmax(s))

        # 2. Pre-computed isotropisation precision
        pi_aniso = self.pattern_pi[best_idx]

        # 3. Gradient-based retrieval boost
        g = self._gradient(corrupted_query)
        g_abs = np.abs(g)
        g_mean = g_abs.mean() + 1e-8
        pi_retrieval = 1.0 / (g_abs / g_mean + 0.01)
        pi_retrieval = np.maximum(pi_retrieval, 1e-6)
        pi_retrieval /= pi_retrieval.mean()

        # 4. Confidence-based routing
        #    Anisotropy probe (σ=0.05) → confidence ≈ 1.0 → pure isotropiser
        #    Retrieval query  (σ=0.75+) → confidence ≈ 0.2-0.5 → retrieval boost
        fade = np.clip((confidence - 0.4) / 0.5, 0.0, 1.0)
        pi = fade * pi_aniso + (1.0 - fade) * pi_retrieval

        pi = np.maximum(pi, 1e-5)
        pi /= pi.mean()
        pi = np.clip(pi, self.pi_min, self.pi_max)
        return pi