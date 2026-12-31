"""Campagne consolidée Kiva : test temporel, méta-entrées avec réglage hors pli.

Préparation : train.csv.gz et test.csv.gz issus du CSV identifié dans provenance.
Le réglage du second étage utilise une validation interne tenue à l'écart.
Les modèles utilisés pour les méta-entrées sont réglés uniquement sur leur pli
d'apprentissage. Les résultats et prédictions sont sauvegardés à chaque tirage.
"""

import argparse, json, os, time, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy.linalg as sla, sklearn
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, train_test_split

RIDGE_GRID = [0.1, 10.0, 100.0, 1000.0, 10000.0]
GB_GRID = [7, 15, 31]


class Design:
    def __init__(self, interval=False):
        self.interval = interval

    def fit(self, df):
        self.cats = ["sector", "country", "partner_id", "month"] + (
            ["repayment_interval"] if self.interval else []
        )
        self.allowed = {}
        for c in self.cats:
            count = df[c].astype(str).value_counts()
            top = count.head(
                20 if c == "country" else 40 if c == "partner_id" else len(count)
            )
            self.allowed[c] = set(top[top >= 5].index)
        self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.enc.fit(self.categorical(df))
        self.scale = StandardScaler().fit(self.raw(df))
        return self

    def categorical(self, df):
        return np.column_stack(
            [
                df[c]
                .astype(str)
                .where(df[c].astype(str).isin(self.allowed[c]), "Autre")
                .values
                for c in self.cats
            ]
        )

    def raw(self, df):
        return np.c_[
            df[["log_nb", "share_female", "len_use"]].values,
            self.enc.transform(self.categorical(df)),
        ]

    def transform(self, df):
        return self.scale.transform(self.raw(df))


class Model:
    def __init__(self, family, param=None, interval=False):
        self.family = family
        self.param = param
        self.interval = interval

    def fit(self, df, y, meta=None):
        self.design = Design(self.interval).fit(df)
        Z = self.design.transform(df)
        self.cols = np.arange(Z.shape[1])
        if self.family == "ols":
            _, R, P = sla.qr(Z, mode="economic", pivoting=True)
            dg = np.abs(np.diag(R))
            rank = int(np.sum(dg > max(dg.max(initial=0) * 1e-10, 1e-12)))
            self.cols = np.sort(P[:rank])
            Z = Z[:, self.cols]
        self.hasmeta = meta is not None
        if self.hasmeta:
            self.mmean = float(np.mean(meta))
            self.msd = max(float(np.std(meta)), 1e-12)
            Z = np.c_[Z, (meta - self.mmean) / self.msd]
        if self.family == "ols":
            self.est = LinearRegression()
        elif self.family == "ridge":
            self.est = Ridge(alpha=self.param, solver="svd")
        elif self.family == "gbm":
            self.est = HistGradientBoostingRegressor(
                max_iter=100,
                learning_rate=0.08,
                max_leaf_nodes=self.param,
                min_samples_leaf=20,
                early_stopping=False,
                random_state=2026,
            )
        self.est.fit(Z, y)
        return self

    def predict(self, df, meta=None):
        Z = self.design.transform(df)[:, self.cols]
        if self.hasmeta:
            Z = np.c_[Z, (meta - self.mmean) / self.msd]
        return self.est.predict(Z)


def grid(family):
    return RIDGE_GRID if family == "ridge" else GB_GRID if family == "gbm" else [None]


def split(n, seed):
    return train_test_split(np.arange(n), test_size=0.2, random_state=seed)


def tune_fit(df, y, family, seed, interval=False):
    if family == "ols":
        return Model(family, interval=interval).fit(df, y), None
    a, b = split(len(df), seed)
    best = (np.inf, None)
    for param in grid(family):
        model = Model(family, param, interval).fit(df.iloc[a], y[a])
        err = np.mean((y[b] - model.predict(df.iloc[b])) ** 2)
        if err < best[0]:
            best = (err, param)
    return Model(family, best[1], interval).fit(df, y), best[1]


def honest_meta(df, y, family, seed, interval=False):
    z = np.empty(len(df))
    for k, (a, b) in enumerate(KFold(3, shuffle=True, random_state=seed).split(df)):
        model, _ = tune_fit(df.iloc[a], y[a], family, seed + 101 + k, interval)
        z[b] = model.predict(df.iloc[b])
    return z


def metrics(y, p, raw, smear):
    predraw = np.exp(p) * smear
    if not np.isfinite(predraw).all():
        raise FloatingPointError("Prédictions non finies")
    return {
        "mse_log": float(np.mean((y - p) ** 2)),
        "mae_log": float(np.mean(np.abs(y - p))),
        "rmse_units": float(np.sqrt(np.mean((raw - predraw) ** 2))),
        "mae_units": float(np.mean(np.abs(raw - predraw))),
        "smearing": float(smear),
        "min_pred_log": float(p.min()),
        "max_pred_log": float(p.max()),
    }


def run(n, reps, data, out, preds, interval=False):
    train = pd.read_csv(data / "train.csv.gz", dtype={"partner_id": str, "month": str})
    test = pd.read_csv(data / "test.csv.gz", dtype={"partner_id": str, "month": str})
    ti = np.random.default_rng(826).choice(len(test), 20000, replace=False)
    test = test.iloc[ti].reset_index(drop=True)
    f = out / f"kiva_consolide_{n}_{int(interval)}.json"
    records = json.loads(f.read_text()) if f.exists() else []
    t0 = time.time()
    print(
        "Kiva :",
        n,
        "prêts ; rythme contractuel :",
        interval,
        ";",
        len(records),
        "calculs terminés sur",
        2 * reps,
    )
    orders = [
        ("montant_duree", ["loan_amount", "term_in_months"]),
        ("duree_montant", ["term_in_months", "loan_amount"]),
    ]
    for order, targets in orders:
        rng = np.random.default_rng(20261012 + n)
        for rep in range(reps):
            # Toujours avancer le générateur, même après une interruption.
            clock = time.time()
            idx = rng.choice(len(train), n, replace=False)
            if any(r["order"] == order and r["rep"] == rep for r in records):
                continue
            df = train.iloc[idx].reset_index(drop=True)
            Y = np.log(df[targets].to_numpy(float))
            YT = np.log(test[targets].to_numpy(float))
            raw = test[targets].to_numpy(float)
            da, dv = split(n, 4400 + rep)
            dev = df.iloc[da]
            val = df.iloc[dv]
            pred = {}
            smears = {}
            chosen = {}

            def retain(name, model, source_model=None, z=None, zt=None):
                pp = model.predict(test, zt) if z is not None else model.predict(test)
                fitp = model.predict(df, z) if z is not None else model.predict(df)
                if source_model is None:
                    p1 = np.full(len(test), np.median(Y[:, 0]))
                    fit1 = np.full(n, np.median(Y[:, 0]))
                else:
                    p1 = source_model.predict(test)
                    fit1 = source_model.predict(df)
                pred[name] = np.c_[p1, pp]
                smears[name] = [
                    np.mean(np.exp(Y[:, 0] - fit1)),
                    np.mean(np.exp(Y[:, 1] - fitp)),
                ]

            med = np.median(Y, axis=0)
            pred["naive"] = np.tile(med, (len(test), 1))
            smears["naive"] = [1.0, 1.0]
            for family in ["ols", "ridge", "gbm"]:
                m1, p1 = tune_fit(df, Y[:, 0], family, 500 + rep, interval)
                m2, p2 = tune_fit(df, Y[:, 1], family, 500 + rep, interval)
                retain("ST_" + family, m2, m1)
                chosen["ST_" + family] = {"first": p1, "second": p2}
                if family == "ols":
                    true = Model("ols", interval=interval).fit(df, Y[:, 1], Y[:, 0])
                    retain("chain_true_ols", true, m1, Y[:, 0], m1.predict(test))
                    z = honest_meta(df, Y[:, 0], family, 800 + rep, interval)
                    cm = Model(family, interval=interval).fit(df, Y[:, 1], z)
                    retain("chain_ols", cm, m1, z, m1.predict(test))
                    continue
                # Second-stage candidates evaluated on an untouched outer validation.
                zdev = honest_meta(dev, Y[da, 0], family, 900 + rep, interval)
                firstdev, _ = tune_fit(dev, Y[da, 0], family, 1900 + rep, interval)
                zv = firstdev.predict(val)
                best = (np.inf, None)
                for par in grid(family):
                    cm = Model(family, par, interval).fit(dev, Y[da, 1], zdev)
                    error = np.mean((Y[dv, 1] - cm.predict(val, zv)) ** 2)
                    if error < best[0]:
                        best = (error, par)
                z = honest_meta(df, Y[:, 0], family, 1800 + rep, interval)
                zt = m1.predict(test)
                cm = Model(family, best[1], interval).fit(df, Y[:, 1], z)
                retain("chain_" + family, cm, m1, z, zt)
                chosen["chain_" + family] = {"first": p1, "second": best[1]}
                if family == "gbm":
                    cl = Model("ols", interval=interval).fit(df, Y[:, 1], z)
                    retain("chain_gbm_lin", cl, m1, z, zt)
            row = {
                "n": n,
                "rep": rep,
                "order": order,
                "interval_feature": interval,
                "parameters": chosen,
                "metrics": {},
                "seconds": time.time() - clock,
            }
            for name, P in pred.items():
                row["metrics"][name] = {
                    targets[j]: metrics(YT[:, j], P[:, j], raw[:, j], smears[name][j])
                    for j in [0, 1]
                }
            row["true_ols_prediction_gap"] = float(
                np.max(np.abs(pred["chain_true_ols"][:, 1] - pred["ST_ols"][:, 1]))
            )
            records.append(row)
            if preds is not None:
                np.savez_compressed(
                    preds / f"kiva_{n}_{order}_{rep:02}_{int(interval)}.npz",
                    loan_ids=test["id"].values,
                    y_log=YT,
                    y_units=raw,
                    training_ids=df["id"].values,
                    targets=np.array(targets),
                    **{f"pred_{k}": v.astype(np.float32) for k, v in pred.items()},
                    **{f"smear_{k}": np.array(v) for k, v in smears.items()},
                )
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, allow_nan=False))
            tmp.replace(f)
            print(
                f'n={n} order={order} rep={rep+1}/{reps} seconds={row["seconds"]:.1f} total={time.time()-t0:.1f}',
                flush=True,
            )
    return records


def campagne(data, out):
    out.mkdir(exist_ok=True, parents=True)
    for n in (300, 1000, 3000, 10000):
        run(n, 20, data, out, None)
    run(3000, 5, data, out, None, True)


# La campagne historique utilise d'autres règles que la campagne principale.
def historique(source, out, mulan):
    traces, cv_meta = mulan.traces, mulan.cv_meta

    def save(key, value):
        f = out / (key + ".json")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, allow_nan=False, default=lambda x: x.item()))
        tmp.replace(f)

    def load(key, fallback):
        f = out / (key + ".json")
        return json.loads(f.read_text()) if f.exists() else fallback

    import numpy as np, pandas as pd

    d = pd.read_csv(
        source,
        usecols=[
            "loan_amount",
            "term_in_months",
            "sector",
            "country",
            "partner_id",
            "repayment_interval",
            "borrower_genders",
            "use",
            "date",
        ],
    )
    d = d.dropna(
        subset=[
            "loan_amount",
            "term_in_months",
            "sector",
            "country",
            "repayment_interval",
            "borrower_genders",
            "partner_id",
        ]
    )
    d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y")
    d["y1"] = np.log(d["loan_amount"])
    d["y2"] = np.log(d["term_in_months"])
    g = d["borrower_genders"].str.split(", ")
    d["n_borrowers"] = g.str.len()
    d["share_female"] = g.apply(lambda l: np.mean([x == "female" for x in l]))
    d["log_nb"] = np.log(d["n_borrowers"])
    d["len_use"] = np.log1p(d["use"].fillna("").str.len())
    d["month"] = d["date"].dt.month
    train = d[d["date"].dt.year == 2014].copy()
    test = d[d["date"].dt.year == 2015].copy()
    top_c = train["country"].value_counts().index[:20]
    top_p = train["partner_id"].value_counts().index[:40]
    for df in (train, test):
        df["country_g"] = np.where(df["country"].isin(top_c), df["country"], "Autre")
        df["partner_g"] = np.where(
            df["partner_id"].isin(top_p),
            df["partner_id"].astype(int).astype(str),
            "Autre",
        )
    cats = ["sector", "country_g", "partner_g", "repayment_interval"]
    nums = ["log_nb", "share_female", "len_use"]

    def design(df, cols=None):
        Z = pd.get_dummies(df[cats].astype(str), drop_first=False).astype(float)
        Z = pd.concat(
            [df[nums].reset_index(drop=True), Z.reset_index(drop=True)], axis=1
        )
        m = (
            pd.get_dummies(df["month"].astype(str), prefix="m")
            .astype(float)
            .reset_index(drop=True)
        )
        Z = pd.concat([Z, m], axis=1)
        if cols is not None:
            Z = Z.reindex(columns=cols, fill_value=0.0)
        return Z

    Ztr = design(train)
    Zte = design(test, Ztr.columns)

    D = dict(
        Xtr=Ztr.values,
        Xte=Zte.values,
        y_tr=train[["y1", "y2"]].values,
        y_te=test[["y1", "y2"]].values,
    )

    def select(X):
        keep = [
            j for j in range(X.shape[1]) if np.count_nonzero(X[:, j] - X[0, j]) >= 5
        ]
        Z = X[:, keep] - X[:, keep].mean(0)
        _, R, P = sla.qr(Z, mode="economic", pivoting=True)
        dg = np.abs(np.diag(R))
        r = int(np.sum(dg > 1e-8 * dg[0]))
        return [keep[i] for i in sorted(P[:r])]

    rows = load("diagnostic_stabilite", [])
    for order, cy in [("montant_duree", [0, 1]), ("duree_montant", [1, 0])]:
        rng = np.random.default_rng(41)
        ti = rng.choice(len(D["Xte"]), 30000, replace=False)
        T0 = D["Xte"][ti]
        YT = D["y_te"][ti][:, cy]
        for n, reps in [(300, 40), (1000, 30), (3000, 15), (10000, 8)]:
            for rep in range(reps):
                ix = rng.choice(len(D["Xtr"]), n, replace=False)
                Z = D["Xtr"][ix]
                Y = D["y_tr"][ix][:, cy]
                if n < 3000 or any(
                    r["order"] == order and r["n"] == n and r["rep"] == rep
                    for r in rows
                ):
                    continue
                cols = select(Z)
                X = Z[:, cols] - Z[:, cols].mean(0)
                Xt = T0[:, cols] - Z[:, cols].mean(0)
                y = Y - Y.mean(0)
                yt = YT - Y.mean(0)
                p = X.shape[1]
                b1 = np.linalg.lstsq(X, y[:, 0], rcond=None)[0]
                b2 = np.linalg.lstsq(X, y[:, 1], rcond=None)[0]
                r1 = y[:, 0] - X @ b1
                V = np.linalg.inv(X.T @ X)
                z_inv = np.empty(n)
                z_svd = np.empty(n)
                minsing = []
                rankdef = 0
                relgap = []
                conditions = []
                for tr, te in KFold(10, shuffle=True, random_state=rep).split(X):
                    sv = np.linalg.svd(X[tr], compute_uv=False)
                    rank = int(np.sum(sv > 1e-10 * sv[0]))
                    rankdef += rank < p
                    minsing.append(float(sv[-1] / sv[0]))
                    conditions.append(float(sv[0] / max(sv[-1], 1e-300)))
                    z_svd[te] = X[te] @ np.linalg.lstsq(X[tr], y[tr, 0], rcond=None)[0]
                    B = np.eye(len(te)) - X[te] @ V @ X[te].T
                    z_inv[te] = y[te, 0] - np.linalg.solve(B, r1[te])
                mse = lambda f: float(np.mean((yt[:, 1] - f) ** 2))
                base = mse(Xt @ b2)
                pred = {}
                for name, z in [("inverse", z_inv), ("svd", z_svd)]:
                    c = np.linalg.lstsq(np.c_[X, z], y[:, 1], rcond=None)[0]
                    pred[name] = mse(Xt @ c[:-1] + c[-1] * (Xt @ b1))
                row = {
                    "order": order,
                    "n": n,
                    "rep": rep,
                    "p": p,
                    "rank_deficient_folds": int(rankdef),
                    "min_singular_ratio": min(minsing),
                    "max_condition": max(conditions),
                    "meta_relative_gap": float(
                        np.linalg.norm(z_inv - z_svd)
                        / max(np.linalg.norm(z_svd), 1e-15)
                    ),
                    "mse_ST": base,
                    "ratio_inverse": pred["inverse"] / base,
                    "ratio_svd": pred["svd"] / base,
                }
                rows.append(row)
                save("diagnostic_stabilite", rows)
                print("Diagnostic A", order, n, rep + 1, "/", reps, flush=True)

    save("diagnostic_stabilite", rows)

    from sklearn.model_selection import cross_val_predict
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB

    grid = np.logspace(-3, 4, 36)

    def ridge(X, y, l):
        return np.linalg.solve(X.T @ X + l * np.eye(X.shape[1]), X.T @ y)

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

    def select(X):
        keep = [
            j for j in range(X.shape[1]) if np.count_nonzero(X[:, j] - X[0, j]) >= 5
        ]
        Xc = X[:, keep] - X[:, keep].mean(0)
        Q, R, P = sla.qr(Xc, mode="economic", pivoting=True)
        dg = np.abs(np.diag(R))
        r = int(np.sum(dg > 1e-8 * dg[0]))
        return [keep[i] for i in sorted(P[:r])]

    def gbm():
        return HGB(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            random_state=0,
        )

    res = load("reproduction_kiva_paper", {})
    for order, cols_y in [("montant->duree", [0, 1]), ("duree->montant", [1, 0])]:
        rng = np.random.default_rng(41)
        Xtr_all, Xte_all = D["Xtr"], D["Xte"]
        Ytr_all, Yte_all = D["y_tr"][:, cols_y], D["y_te"][:, cols_y]
        te_idx = rng.choice(len(Xte_all), 30000, replace=False)
        Xte0 = Xte_all[te_idx]
        Yte = Yte_all[te_idx]
        res.setdefault(order, [])
        for n, reps in [(300, 40), (1000, 30), (3000, 15), (10000, 8)]:
            if any(r["n"] == n for r in res[order]):
                for _ in range(reps):
                    rng.choice(len(Xtr_all), n, replace=False)
                continue
            t0 = time.time()
            keys = [
                "ST_ols",
                "chain_ols_true",
                "chain_ols_cv",
                "ST_ridge",
                "chain_ridge_cv",
                "correction",
                "ST_gbm",
                "chain_gbm_lin",
                "chain_gbm_gbm",
                "d_obs",
                "d_pred",
                "rho",
                "kappa",
                "p",
                "rop",
            ]
            R = {k: [] for k in keys}
            state = load("progression_A", {})
            if state.get("order") == order and state["n"] == n:
                R = state["R"]
            for rep in range(reps):
                idx = rng.choice(len(Xtr_all), n, replace=False)
                if rep < len(R["ST_ols"]):
                    continue
                print("Campagne A", order, n, rep + 1, "/", reps, flush=True)
                X0 = Xtr_all[idx]
                Y = Ytr_all[idx]
                cols = select(X0)
                mu = X0[:, cols].mean(0)
                X = X0[:, cols] - mu
                Xt = Xte0[:, cols] - mu
                my = Y.mean(0)
                y1 = Y[:, 0] - my[0]
                y2 = Y[:, 1] - my[1]
                p = X.shape[1]
                mse = lambda f: np.mean((Yte[:, 1] - my[1] - f) ** 2)
                folds = list(KFold(10, shuffle=True, random_state=rep).split(X))
                S = X.T @ X / n
                trA, trA2, trG, V, B = traces(X, folds, S)
                b1 = V @ (X.T @ y1)
                b2 = V @ (X.T @ y2)
                r1 = y1 - X @ b1
                r2 = y2 - X @ b2
                s1 = r1 @ r1 / (n - p)
                s2 = r2 @ r2 / (n - p)
                rho = (r1 @ r2 / (n - p)) / np.sqrt(s1 * s2)
                st = mse(Xt @ b2)
                R["ST_ols"].append(st)
                c = np.linalg.lstsq(np.c_[X, y1], y2, rcond=None)[0]
                R["chain_ols_true"].append(mse(Xt @ c[:-1] + c[-1] * (Xt @ b1)))
                z = cv_meta(y1, X, V, B)
                c = np.linalg.lstsq(np.c_[X, z], y2, rcond=None)[0]
                ch = mse(Xt @ c[:-1] + c[-1] * (Xt @ b1))
                R["chain_ols_cv"].append(ch)
                R["d_obs"].append(ch - st)
                R["d_pred"].append(
                    s2 * (rho**2 * p**2 / trA2**2 + (1 - rho**2) / trA2) * trG
                )
                l = loo_l(X, y2)
                b2r = ridge(X, y2, l)
                b1r = ridge(X, y1, l)
                R["ST_ridge"].append(mse(Xt @ b2r))
                zr = np.empty(n)
                for ftr, fte in folds:
                    zr[fte] = X[fte] @ ridge(X[ftr], y1[ftr], l)
                Z = np.c_[X, zr]
                cr = np.linalg.solve(Z.T @ Z + l * np.eye(p + 1), Z.T @ y2)
                R["chain_ridge_cv"].append(mse(Xt @ cr[:-1] + cr[-1] * (Xt @ b1r)))
                chat = p * (r1 @ r2 / (n - p)) / ((X @ b1) @ (X @ b1))
                R["correction"].append(mse(Xt @ (b2r - chat * b1r)))
                R["kappa"].append(rho**2 * p * s1 / ((X @ b1) @ (X @ b1)))
                R["rho"].append(rho)
                R["p"].append(p)
                g2 = gbm().fit(X, y2)
                R["ST_gbm"].append(mse(g2.predict(Xt)))
                zg = cross_val_predict(
                    gbm(), X, y1, cv=KFold(5, shuffle=True, random_state=rep)
                )
                zt = gbm().fit(X, y1).predict(Xt)
                cl = np.linalg.lstsq(np.c_[X, zg], y2, rcond=None)[0]
                R["chain_gbm_lin"].append(mse(Xt @ cl[:-1] + cl[-1] * zt))
                R["chain_gbm_gbm"].append(
                    mse(gbm().fit(np.c_[X, zg], y2).predict(np.c_[Xt, zt]))
                )
                save("progression_A", dict(order=order, n=n, R=R))
            base = np.array(R["ST_ols"])
            row = {"n": n, "reps": reps}
            for k in [
                "chain_ols_true",
                "chain_ols_cv",
                "ST_ridge",
                "chain_ridge_cv",
                "correction",
                "ST_gbm",
                "chain_gbm_lin",
                "chain_gbm_gbm",
            ]:
                v = np.array(R[k]) / base
                row[k] = [float(v.mean()), float(v.std(ddof=1) / np.sqrt(reps))]
            row["d_obs"] = [
                float(np.mean(R["d_obs"])),
                float(np.std(R["d_obs"], ddof=1) / np.sqrt(reps)),
            ]
            row["d_pred"] = float(np.mean(R["d_pred"]))
            row["gap_true"] = float(
                np.max(np.abs(np.array(R["chain_ols_true"]) - base))
            )
            for k in ["rho", "kappa", "p"]:
                row[k] = float(np.mean(R[k]))
            row["st_mse"] = float(base.mean())
            res[order].append(row)
            print(order, json.dumps(row), "%.0fs" % (time.time() - t0), flush=True)
            save("reproduction_kiva_paper", res)
