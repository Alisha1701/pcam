from __future__ import annotations
from typing import Any
import numpy as np
from adapter import Adapter

class DynamicsAgent(Adapter):
    """
    Option C: Dynamics-aware precision (Geometry tracking)
    Boosts dimensions where the query needs to move to reach the nearest valid attractor.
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

        # 1. Project the query onto the pattern manifold to guess the true target
        s = self._softmax(corrupted_query)
        target_guess = self.X.T @ s
        
        # 2. Compute the discrepancy vector (where do we need to go?)
        direction = target_guess - corrupted_query
        
        # 3. Boost dimensions with large discrepancy.
        # This forces the dynamics to rapidly close the gap in the required directions
        # rather than wandering along flat gradient manifolds.
        pi = np.abs(direction) + 0.1
        
        # Normalize and clip
        pi /= pi.mean()
        pi = np.clip(pi, self.pi_min, self.pi_max)

        return pi
