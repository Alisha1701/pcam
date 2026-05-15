from __future__ import annotations
from typing import Any
import numpy as np
from adapter import Adapter

class PhysicsAgent(Adapter):
    """
    Physics-informed agent with Anisotropy-Retrieval fading.
    Fades out the noisy retrieval gradient when close to the equilibrium
    so it doesn't destroy the true Hessian spread during the anisotropy probe.
    """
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

    def _softmax(self, a: np.ndarray) -> np.ndarray:
        z = self.beta * (self.X @ a)
        z -= z.max()
        e = np.exp(z)
        return e / e.sum()

    def predict_precision(self, corrupted_query: np.ndarray) -> np.ndarray:
        q_norm = np.linalg.norm(corrupted_query)
        if q_norm < 1e-12:
            return np.ones(self.N)

        s = self._softmax(corrupted_query)
        confidence = s.max()
        
        # 1. Anisotropy Factor (Theorem F3 approximation)
        # The probe is near the exact equilibrium where s is very sharp.
        # We compute H at the approximated target to get the structural diagonal.
        target_guess = self.X.T @ s
        s_t = self._softmax(target_guess)
        D = np.diag(s_t) - np.outer(s_t, s_t)
        H_approx = self.R - self.eta * self.beta * (self.X.T @ (D @ self.X))
        h_diag = np.diag(0.5 * (H_approx + H_approx.T))
        
        pi_aniso = 1.0 / np.maximum(h_diag, 1e-6)
        pi_aniso /= pi_aniso.mean()

        # 2. Retrieval Factor (High gain mapping for trapped features)
        g = self.R @ corrupted_query - self.eta * (self.X.T @ s)
        g_abs = np.abs(g)
        g_mean = g_abs.mean() + 1e-8
        pi_retrieval = 1.0 + 0.60 * (1.0 - (g_abs / g_mean))
        pi_retrieval = np.maximum(pi_retrieval, 0.001)
        pi_retrieval /= pi_retrieval.mean()

        # 3. Fade Mechanism
        # Map confidence from [0.7, 0.99] -> fade [1.0, 0.0]
        # High confidence = 0 fade, Low confidence = 1.0 fade
        fade = np.clip((0.95 - confidence) * 10.0, 0.0, 1.0)
        
        pi = pi_aniso * (pi_retrieval ** fade)
        
        pi = np.maximum(pi, 1e-5)
        pi /= pi.mean()
        pi = np.clip(pi, self.pi_min, self.pi_max)

        return pi
