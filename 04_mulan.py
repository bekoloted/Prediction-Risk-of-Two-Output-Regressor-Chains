import numpy as np, pickle, glob, os, json, time, importlib, zlib, scipy.linalg as sla
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import KFold
import numpy as np
from sklearn.model_selection import KFold


def fold_blocks(X, folds):
    """Retourne V=(X'X)^-1, liste (te, Dkk, Wkk) avec Dkk=(I-Hkk)^-1, Wkk=Dkk-I."""
    V = np.linalg.inv(X.T @ X)
    out = []
    for _, te in folds:
        Xk = X[te]
        Hkk = Xk @ V @ Xk.T
        Dkk = np.linalg.inv(np.eye(len(te)) - Hkk)
        out.append((te, Dkk, Dkk - np.eye(len(te)), Hkk))
    return V, out


def traces(X, folds, Sigma):
    """tr(A), tr(A^2), tr(G) sans matrice n x n."""
    n, p = X.shape
    V, B = fold_blocks(X, folds)
    trW = sum(np.trace(W) for _, _, W, _ in B)
    trWH = sum(np.trace(W @ H) for _, _, W, H in B)
    trA = -(trW - trWH)
    trW2 = sum(np.sum(W * W) for _, _, W, _ in B)
    trW2H = sum(np.trace(W @ W @ H) for _, _, W, H in B)
    XWX = sum(X[te].T @ W @ X[te] for te, _, W, _ in B)
    T = XWX @ V
    trA2 = trW2 - 2 * trW2H + np.trace(T @ T)
    U = np.zeros_like(X)
    for te, D, _, _ in B:
        U[te] = D @ X[te]
    C = U.T @ U - (U.T @ X) @ V @ (X.T @ U)
    trG = np.trace(Sigma @ V @ C @ V)
    return trA, trA2, trG, V, B


def cv_meta(y, X, V, B):
    """Prediction hors pli exacte : z = y - D r."""
    r = y - X @ (V @ (X.T @ y))
    z = y.copy()
    for te, D, _, _ in B:
        z[te] = y[te] - D @ r[te]
    return z


class Safe(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith("numpy") and name in ("dtype", "ndarray", "_reconstruct"):
            return getattr(
                importlib.import_module(
                    mod.replace("numpy.core", "numpy._core")
                    if mod.startswith("numpy.core")
                    else mod
                ),
                name,
            )
        raise pickle.UnpicklingError(f"interdit: {mod}.{name}")


from pathlib import Path

DATA = Path(__file__).resolve().parent / "donnees" / "mtr"


def load(name):
    with open(os.path.join(DATA, name + ".pickle"), "rb") as f:
        d = Safe(f).load()
    return np.asarray(d["X"], float), np.asarray(d["Y"], float)


def ridge(X, y, l):
    return np.linalg.solve(X.T @ X + l * np.eye(X.shape[1]), X.T @ y)


grid = np.logspace(-3, 4, 36)


def loo_l(X, y):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Uy = U.T @ y
    best = None
    for l in grid:
        f = s**2 / (s**2 + l)
        h = (U**2) @ f
        e = np.mean(((y - U @ (f * Uy)) / (1 - h)) ** 2)
        if best is None or e < best[0]:
            best = (e, l)
    return best[1]


def campagne(out, refs):
    out.mkdir(exist_ok=True, parents=True)
    names = "andro,atp1d,atp7d,edm,enb,oes10,oes97,scm1d,scm20d,slump".split(",")
    f = out / "reproduction_mtr_bench.json"
    R_SPLITS = 30
    K = 10
    out = json.loads(f.read_text()) if f.exists() else []
    import hashlib

    for name in names:
        filename = DATA / (name + ".pickle")
        if hashlib.sha256(filename.read_bytes()).hexdigest() != next(
            x["sha256"] for x in refs if x["name"] == filename.name
        ):
            raise ValueError("Empreinte incorrecte : " + name)
        if any(x["dataset"] == name for x in out):
            continue
        t0 = time.time()
        X0, Y0 = load(name)
        n0, p0 = X0.shape
        q = Y0.shape[1]
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        pairs = [(a, b) for a in range(q) for b in range(q) if a != b]
        if len(pairs) > 12:
            pairs = [pairs[i] for i in rng.choice(len(pairs), 12, replace=False)]
        rec = {
            pr: {
                k: []
                for k in [
                    "d_obs",
                    "d_pred",
                    "st",
                    "gap_true",
                    "ridge_st",
                    "ridge_ch",
                    "corr",
                    "kappa",
                    "rho",
                    "better",
                    "gbm",
                ]
            }
            for pr in pairs
        }
        dims = []
        checkpoint = f.with_name("progression_mulan.json")
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            if state["name"] == name:
                dims = state["dims"]
                rec = dict(zip(pairs, state["values"]))
        for s in range(R_SPLITS):
            if s % 5 == 0:
                print(name, "découpage", s + 1, "sur", R_SPLITS, flush=True)
            perm = rng.permutation(n0)
            if s < len(dims):
                continue
            ntr = int(0.6 * n0)
            tr, te = perm[:ntr], perm[ntr:]
            Xtr, Xte = X0[tr], X0[te]
            keep = Xtr.std(0) > 1e-10
            Xtr, Xte = Xtr[:, keep], Xte[:, keep]
            mu, sd = Xtr.mean(0), Xtr.std(0)
            Xtr = (Xtr - mu) / sd
            Xte = (Xte - mu) / sd
            Q_, R_, Pv = sla.qr(Xtr, mode="economic", pivoting=True)
            dg = np.abs(np.diag(R_))
            rk = int(np.sum(dg > 1e-8 * dg[0]))
            cols = np.sort(Pv[:rk])
            Xtr, Xte = Xtr[:, cols], Xte[:, cols]
            dmax = max(2, min(Xtr.shape[1], ntr // 4))
            if Xtr.shape[1] > dmax:
                U, S_, Vt = np.linalg.svd(Xtr, full_matrices=False)
                P = Vt[:dmax].T
                Xtr = Xtr @ P
                Xte = Xte @ P
            n, p = Xtr.shape
            dims.append(p)
            folds = list(KFold(K, shuffle=True, random_state=s).split(Xtr))
            Sig = Xtr.T @ Xtr / n
            trA, trA2, trG, V, B = traces(Xtr, folds, Sig)
            my, sy = Y0[tr].mean(0), Y0[tr].std(0)
            sy[sy == 0] = 1
            Ytr = (Y0[tr] - my) / sy
            Yte = (Y0[te] - my) / sy
            for a, b in pairs:
                y1, y2 = Ytr[:, a], Ytr[:, b]
                t2 = Yte[:, b]
                b1 = V @ (Xtr.T @ y1)
                b2 = V @ (Xtr.T @ y2)
                r1 = y1 - Xtr @ b1
                r2 = y2 - Xtr @ b2
                s1 = r1 @ r1 / (n - p)
                s2 = r2 @ r2 / (n - p)
                rho = (r1 @ r2 / (n - p)) / np.sqrt(s1 * s2)
                mse = lambda f: np.mean((t2 - f) ** 2)
                st = mse(Xte @ b2)
                # chaine vraie y1
                Z = np.c_[Xtr, y1]
                c = np.linalg.lstsq(Z, y2, rcond=None)[0]
                gap = abs(mse(Xte @ c[:-1] + c[-1] * (Xte @ b1)) - st)
                # chaine hors pli
                z = cv_meta(y1, Xtr, V, B)
                Z = np.c_[Xtr, z]
                c = np.linalg.lstsq(Z, y2, rcond=None)[0]
                ch = mse(Xte @ c[:-1] + c[-1] * (Xte @ b1))
                pred = s2 * (rho**2 * p**2 / trA2**2 + (1 - rho**2) / trA2) * trG
                # ridge
                l = loo_l(Xtr, y2)
                b2r = ridge(Xtr, y2, l)
                b1r = ridge(Xtr, y1, l)
                zr = np.empty(n)
                for ftr, fte in folds:
                    zr[fte] = Xtr[fte] @ ridge(Xtr[ftr], y1[ftr], l)
                Z = np.c_[Xtr, zr]
                cr = np.linalg.solve(Z.T @ Z + l * np.eye(p + 1), Z.T @ y2)
                chat = p * (r1 @ r2 / (n - p)) / ((Xtr @ b1) @ (Xtr @ b1))
                R = rec[(a, b)]
                R["d_obs"].append(ch - st)
                R["d_pred"].append(pred)
                R["st"].append(st)
                R["gap_true"].append(gap)
                R["ridge_st"].append(mse(Xte @ b2r))
                R["ridge_ch"].append(mse(Xte @ cr[:-1] + cr[-1] * (Xte @ b1r)))
                R["corr"].append(mse(Xte @ (b2r - chat * b1r)))
                if s < 5:
                    R["gbm"].append(
                        mse(
                            HGB(
                                max_iter=200,
                                learning_rate=0.08,
                                max_leaf_nodes=15,
                                random_state=0,
                            )
                            .fit(Xtr, y2)
                            .predict(Xte)
                        )
                        / st
                    )
                R["kappa"].append(rho**2 * p * s1 / ((Xtr @ b1) @ (Xtr @ b1)))
                R["rho"].append(abs(rho))
                R["better"].append(ch < st)
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(name=name, dims=dims, values=list(rec.values())),
                    default=lambda x: x.item(),
                    allow_nan=False,
                )
            )
            tmp.replace(checkpoint)
        P = {k: np.array([np.mean(rec[pr][k]) for pr in pairs]) for k in rec[pairs[0]]}
        row = dict(
            dataset=name,
            n=n0,
            p_orig=p0,
            p_used=float(np.mean(dims)),
            q=q,
            pairs=len(pairs),
            d_obs=float(P["d_obs"].mean()),
            d_obs_se=(
                float(P["d_obs"].std(ddof=1) / np.sqrt(len(pairs)))
                if len(pairs) > 1
                else float(np.std(rec[pairs[0]]["d_obs"]) / np.sqrt(R_SPLITS))
            ),
            d_pred=float(P["d_pred"].mean()),
            rel_chain=float(np.mean((P["d_obs"] + P["st"]) / P["st"])),
            pairs_chain_worse=int(np.sum(P["d_obs"] > 0)),
            pct_cases_better=float(100 * np.mean(P["better"])),
            gap_true=float(P["gap_true"].max()),
            ridge_vs_ols=float(np.mean(P["ridge_st"] / P["st"])),
            ridge_chain=float(np.mean(P["ridge_ch"] / P["ridge_st"])),
            correction=float(np.mean(P["corr"] / P["ridge_st"])),
            kappa=float(P["kappa"].mean()),
            gbm_vs_ols=float(P["gbm"].mean()),
            rho=float(P["rho"].mean()),
            st_mse=float(P["st"].mean()),
            pair_obs=P["d_obs"].tolist(),
            pair_pred=P["d_pred"].tolist(),
        )
        out.append(row)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, allow_nan=False))
        tmp.replace(f)
        print(
            f"{name:7s} n={n0:5d} p={p0:3d}->{row['p_used']:6.1f} q={q:2d} paires={len(pairs):2d} | dMSE obs={row['d_obs']:.4f}±{row['d_obs_se']:.4f} pred={row['d_pred']:.4f} | chaine/ST={row['rel_chain']:.3f} paires pires={row['pairs_chain_worse']}/{len(pairs)} cas meilleurs={row['pct_cases_better']:.0f}% | ecart vraie y1={row['gap_true']:.1e} | ridge ch/st={row['ridge_chain']:.3f} corr/st={row['correction']:.3f} kappa={row['kappa']:.3f} gbm/ols={row['gbm_vs_ols']:.2f} |rho|={row['rho']:.2f} ({time.time()-t0:.0f}s)",
            flush=True,
        )
