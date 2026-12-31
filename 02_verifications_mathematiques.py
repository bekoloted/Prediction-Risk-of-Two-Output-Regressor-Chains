# Contrôles numériques complémentaires aux preuves du manuscrit.
import numpy as np, json
from fractions import Fraction


def verifier(out):
    X = np.array([[1.0], [2.0]])
    V = np.linalg.inv(X.T @ X)
    H = X @ V @ X.T
    M = np.eye(2) - H
    W = np.diag(1 / np.diag(M)) - np.eye(2)
    B = V @ X.T @ W @ M
    np.testing.assert_allclose(B, [[-0.6, 0.3]])
    np.testing.assert_allclose(B.T @ B, 0.45 * M)
    ratio = 1 + np.trace(B.T @ B) / V[0, 0]
    np.testing.assert_allclose(ratio, 3.25)
    # Annulation de la correction avec la réponse réelle et pénalités égales.
    rng = np.random.default_rng(47)
    X = rng.normal(size=(60, 4))
    y, z = rng.normal(size=(2, 60))
    Z = np.c_[X, z]
    gaps = []
    for pen in (0, 10):
        T = np.linalg.solve(X.T @ X + pen * np.eye(4), X.T)
        coef = np.linalg.solve(Z.T @ Z + pen * np.eye(5), Z.T @ y)
        gap = np.max(np.abs(coef[:4] + coef[4] * (T @ z) - T @ y))
        if gap > 1e-10:
            raise ArithmeticError("Échec du contrôle d’annulation")
        gaps.append(float(gap))
    print("Rang un :", ratio, "; écarts après annulation :", gaps)
    # Calcul en fractions, puis simulation à bruit positif.
    n, p, K = 100, 20, 5
    lam = 40.0
    B2 = Fraction(4)
    sigma2sq = Fraction(4)
    s = Fraction(5, 7)
    t = Fraction(2, 3)
    c = t * s * (1 - t) / (1 + t * t * s * B2)
    h = 1 + c * B2
    chain = B2 * (1 - s * h) ** 2 + sigma2sq * s * s / Fraction(n) * (p - 1 + h * h)
    v = sigma2sq * Fraction(p, n)
    opt = B2 * v / (B2 + v)
    assert chain < opt
    rng = np.random.default_rng(10140)
    N = 30000
    X = np.tile(np.sqrt(20) * np.eye(p), (K, 1))
    beta = np.zeros(p)
    beta[0] = 2
    Y1 = X @ beta[:, None] + 0.1 * rng.normal(size=(n, N))
    Y2 = X @ beta[:, None] + 2 * rng.normal(size=(n, N))
    b1 = X.T @ Y1 / (n + lam)
    b2 = X.T @ Y2 / (n + lam)
    z = np.zeros_like(Y1)
    for k in range(K):
        te = np.arange(k * p, (k + 1) * p)
        tr = np.setdiff1d(np.arange(n), te)
        z[te] = X[te] @ (X[tr].T @ Y1[tr] / (80 + lam))
    My = Y2 - X @ b2
    Mz = z - X @ (X.T @ z / (n + lam))
    g = np.sum(z * My, axis=0) / (np.sum(z * Mz, axis=0) + lam)
    d = b1 - X.T @ z / (n + lam)
    bc = b2 + d * g
    loss = np.sum((bc - beta[:, None]) ** 2, axis=0)
    bo = X.T @ Y2 / (n + 20)
    base = np.sum((bo - beta[:, None]) ** 2, axis=0)
    diff = loss - base
    result = {
        "n": n,
        "p": p,
        "K": K,
        "chain_lambda": 40.0,
        "best_scalar_ridge_lambda": 20.0,
        "limit_sigma1": 0.0,
        "rho_positive_noise_case": 0.0,
        "s": str(s),
        "t": str(t),
        "c": str(c),
        "h": str(h),
        "risk_chain_exact_sigma1_zero": float(chain),
        "risk_chain_exact_fraction": str(chain),
        "risk_best_scalar_ST_exact": float(opt),
        "risk_ST_exact_fraction": str(opt),
        "existence_positive_sigma1": "Expected chain risk is continuous in sigma1 on compact intervals by positive lambda and Gaussian polynomial domination. The strict inequality persists for small positive sigma1 with independent noises.",
        "sigma1_mc": 0.1,
        "sigma2_mc": 2.0,
        "repetitions": N,
        "risk_chain_mc": float(loss.mean()),
        "risk_chain_mc_se": float(loss.std(ddof=1) / np.sqrt(N)),
        "risk_ST_mc": float(base.mean()),
        "paired_difference_mc": float(diff.mean()),
        "paired_se_mc": float(diff.std(ddof=1) / np.sqrt(N)),
    }

    if chain != Fraction(451604, 1002001) or opt != Fraction(2, 3):
        raise ArithmeticError("Ridge")
    result.update(rang_un=ratio, annulation=gaps)
    print("Risque ridge :", float(chain), "contre", float(opt))
    (out / "mathematiques.json").write_text(json.dumps(result, indent=2))
