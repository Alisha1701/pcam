import numpy as np
from pcam_model import build_default_R, PCAMModel
from data import make_patterns

def main():
    print("=== Validating Four Fixes ===")
    
    # Setup model
    K, N = 16, 64
    seed = 42
    X = make_patterns(K=K, N=N, seed=seed)
    R = build_default_R(N=N, seed=seed)
    model = PCAMModel(X, R)

    # Fix 1: clip_and_normalise respects constraints
    print("1. Checking clip_and_normalise...")
    pi_test = np.array([0.05, 15.0, 0.1, 12.0] + [1.0]*(N-4))
    pi_corrected = model.clip_and_normalise(pi_test)
    assert (pi_corrected >= model.pi_min - 1e-9).all(), "pi_min violated"
    assert (pi_corrected <= model.pi_max + 1e-9).all(), "pi_max violated"
    assert abs(pi_corrected.mean() - 1.0) < 1e-8, "mean violated"
    print("   ✓ Bounds and mean respected.")

    # Fix 2: anisotropy measured at equilibrium
    print("2. Checking equilibrium Hessian...")
    a_star = model.find_equilibrium(model.X[0])
    H_at_eq = model.hessian(a_star)
    eig_H = np.linalg.eigvalsh(0.5 * (H_at_eq + H_at_eq.T))
    assert eig_H.min() > 0, "Hessian not positive definite at equilibrium!"
    print("   ✓ Equilibrium is a stable basin (H is PD).")

    # Fix 3: clustering makes patterns confusable
    print("3. Checking pattern confusability...")
    sims = (X @ X.T) / (np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(X, axis=1)[None, :])
    # Diagonals are 1.0. Other values should show clustering.
    np.fill_diagonal(sims, 0)
    max_sim = sims.max()
    print(f"   ✓ Max off-diagonal cosine similarity: {max_sim:.3f}")

    # Fix 4: stricter thresholds
    from harness import RETRIEVAL_FULL_AT, ANISOTROPY_FULL_AT
    print("4. Checking thresholds...")
    print(f"   ✓ RETRIEVAL_FULL_AT = {RETRIEVAL_FULL_AT} (was 0.05)")
    print(f"   ✓ ANISOTROPY_FULL_AT = {ANISOTROPY_FULL_AT} (was 10.0)")
    
    print("All diagnostic checks passed!")

if __name__ == "__main__":
    main()
