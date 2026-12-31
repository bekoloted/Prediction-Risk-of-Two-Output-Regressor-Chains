"""Sensibilité contrôlée : plis, géométrie des leviers et pénalité fixée.

Reproduction : python main.py 3
Risque de signal exact en Sigma=I, moyenné par Monte-Carlo ; aucun test Kiva.
Les partitions sont répétées sur les mêmes bruits. L'erreur-type est calculée
sur les répétitions de bruit, après moyenne sur les partitions fixées.
"""

from pathlib import Path
import argparse, json, sys, platform, hashlib
import numpy as np

SEED = 20261020
N, P, R, F = 120, 6, 2000, 20
KS = (2, 5, 10)
PENALTIES = (0.0, 10.0)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    base = rng.normal(size=(N, P))
    q, _ = np.linalg.qr(base)
    x0 = np.sqrt(N) * q
    weighted = base.copy()
    weighted[0] *= 20
    q, _ = np.linalg.qr(weighted)
    x1 = np.sqrt(N) * q
    # Alignement des signes QR sans effet sur le Gram ; mêmes coefficients fixés.
    designs = {"diffus": x0, "concentre": x1}
    btrue1 = np.array([1.0, 0.5, 0, 0, 0, 0])
    btrue2 = np.array([0.5, 1.0, 0, 0, 0, 0])
    u = rng.normal(size=(N, R))
    v = rng.normal(size=(N, R))
    e1 = u
    e2 = 0.6 * u + 0.8 * v
    plans = {k: [np.array_split(rng.permutation(N), k) for _ in range(F)] for k in KS}
    rows = []
    arrays = {"bruit1": e1, "bruit2": e2}
    max_error = 0.0
    max_block = 0.0
    for k in KS:
        affectations = np.empty((F, N), dtype=int)
        for fi, folds in enumerate(plans[k]):
            for j, test in enumerate(folds):
                affectations[fi, test] = j
        arrays["plis_K" + str(k)] = affectations
    for name, x in designs.items():
        gram = x.T @ x
        y1 = x @ btrue1[:, None] + e1
        y2 = x @ btrue2[:, None] + e2
        h = x @ np.linalg.solve(gram, x.T)
        hmax = float(np.diag(h).max())
        arrays["X_" + name] = x
        assert np.allclose(gram, N * np.eye(P), atol=1e-10)
        for k in KS:
            for lam in PENALTIES:
                sol = np.linalg.solve(gram + lam * np.eye(P), x.T)
                b1 = sol @ y1
                b2 = sol @ y2
                m2y2 = y2 - x @ b2
                lind = ((b2 - btrue2[:, None]) ** 2).sum(axis=0)
                coefs = []
                losses = []
                corrections = []
                crosses = []
                condmax = 0.0
                eigmin = 1.0
                denmin = np.inf
                for fi, folds in enumerate(plans[k]):
                    oof = np.zeros((N, N))
                    rankmin = P
                    for test in folds:
                        mask = np.ones(N, dtype=bool)
                        mask[test] = False
                        train = np.flatnonzero(mask)
                        xt = x[train]
                        rankmin = min(rankmin, np.linalg.matrix_rank(xt))
                        condmax = max(condmax, float(np.linalg.cond(xt)))
                        eigmin = min(
                            eigmin,
                            float(
                                np.linalg.eigvalsh(
                                    np.eye(len(test)) - h[np.ix_(test, test)]
                                ).min()
                            ),
                        )
                        oof[np.ix_(test, train)] = x[test] @ np.linalg.solve(
                            xt.T @ xt + lam * np.eye(P), xt.T
                        )
                    assert rankmin == P
                    z = oof @ y1
                    d = b1 - sol @ z
                    qz = z - x @ (sol @ z)
                    den = (z * qz).sum(axis=0) + lam
                    assert den.min() > 0
                    denmin = min(denmin, float(den.min()))
                    gamma = (z * m2y2).sum(axis=0) / den
                    correction = d * gamma
                    chain = b2 + correction
                    coefs.append(chain.T)
                    losses.append(((chain - btrue2[:, None]) ** 2).sum(axis=0))
                    corrections.append((correction**2).sum(axis=0))
                    crosses.append(
                        2 * ((b2 - btrue2[:, None]) * correction).sum(axis=0)
                    )
                    if fi == 0:
                        # Vérification indépendante de trois réponses par régression augmentée.
                        for j in (0, 1, 2):
                            augmented = np.column_stack((x, z[:, j]))
                            response = y2[:, j]
                            if lam:
                                augmented = np.vstack(
                                    (augmented, np.sqrt(lam) * np.eye(P + 1))
                                )
                                response = np.r_[response, np.zeros(P + 1)]
                            coef = np.linalg.lstsq(augmented, response, rcond=None)[0]
                            actual = coef[:P] + coef[P] * b1[:, j]
                            max_error = max(
                                max_error, float(np.abs(actual - chain[:, j]).max())
                            )
                        if lam == 0:
                            residual = y1[:, :3] - h @ y1[:, :3]
                            zb = y1[:, :3].copy()
                            for test in folds:
                                zb[test] -= np.linalg.solve(
                                    np.eye(len(test)) - h[np.ix_(test, test)],
                                    residual[test],
                                )
                            max_block = max(
                                max_block, float(np.abs(zb - z[:, :3]).max())
                            )
                coefs = np.stack(coefs)
                losses = np.stack(losses)
                corrections = np.stack(corrections)
                crosses = np.stack(crosses)
                delta = losses.mean(axis=0) - lind
                # Variabilité des prédictions due aux partitions sur un même échantillon.
                sf = (
                    ((coefs - coefs.mean(axis=0, keepdims=True)) ** 2)
                    .sum(axis=2)
                    .mean()
                )
                key = f"{name}_K{k}_lambda{int(lam)}"
                arrays["pertes_" + key] = losses
                arrays["pertes_MI_" + key] = lind
                rows.append(
                    dict(
                        plan=name,
                        K=k,
                        lambda_fixe=lam,
                        h_max=hmax,
                        conditionnement_X=float(np.linalg.cond(x)),
                        conditionnement_sous_plans_max=condmax,
                        min_valeur_propre_retrait=eigmin,
                        risque_MI=float(lind.mean()),
                        risque_chaine=float(losses.mean()),
                        rapport_risques_moyens=float(losses.mean() / lind.mean()),
                        delta=float(delta.mean()),
                        erreur_type_delta=float(delta.std(ddof=1) / np.sqrt(R)),
                        norme_correction_carree=float(corrections.mean()),
                        terme_croise=float(crosses.mean()),
                        sensibilite_plis=float(sf),
                        denominateur_min=denmin,
                    )
                )
    assert max_error < 1e-8 and max_block < 1e-8
    result = dict(
        protocole=dict(
            seed=SEED,
            n=N,
            p=P,
            repetitions_bruit=R,
            partitions_par_K=F,
            K=list(KS),
            penalites_fixes=list(PENALTIES),
            rho=0.6,
            sigma1=1.0,
            sigma2=1.0,
            Sigma="I_p",
            beta1=btrue1.tolist(),
            beta2=btrue2.tolist(),
            bruits="gaussiens conjoints",
            test_fini=False,
            standardisation="X.T X = n I pour les deux plans",
            portee="Sensibilité descriptive conditionnelle à deux plans, aux partitions et aux pénalités fixés ; aucune borne de stabilité algorithmique. Aucune sélection des meilleurs paramètres.",
            erreur_type="Sur les 2000 bruits indépendants, après moyenne des 20 partitions ; pas 40000 réplications indépendantes.",
        ),
        environnement=dict(
            python=sys.version, numpy=np.__version__, plateforme=platform.platform()
        ),
        controles=dict(
            ecart_max_regression_directe=max_error,
            ecart_max_retrait_bloc=max_block,
            rangs_sous_plans_valides=True,
        ),
        resultats=rows,
    )
    result["empreinte_script"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out / "sensibilite_chainage.json").write_text(
        json.dumps(result, ensure_ascii=True, indent=2)
    )
    np.savez_compressed(out / "sensibilite_chainage_pertes.npz", **arrays)
    for row in rows:
        print(
            row["plan"],
            row["K"],
            row["lambda_fixe"],
            "ratio",
            round(row["rapport_risques_moyens"], 4),
            "delta",
            round(row["delta"], 6),
            "SE",
            round(row["erreur_type_delta"], 6),
            "S",
            round(row["sensibilite_plis"], 6),
        )
    print("Contrôles", result["controles"])
