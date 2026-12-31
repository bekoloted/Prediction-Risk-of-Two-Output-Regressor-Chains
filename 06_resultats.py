"""Synthèses : séparer les résultats produits des valeurs de référence."""

from pathlib import Path
import csv, json, html
import numpy as np


def bilan(base, source, refs, rapide, figures_seules=False):
    base.mkdir(parents=True, exist_ok=True)
    root = base / "resultats"
    root.mkdir(exist_ok=True)

    def read(name):
        if rapide and name != "sensibilite_chainage":
            return refs[name]
        f = source / (name + ".json")
        if not f.exists():
            raise ValueError(
                "Calcul absent : " + name + " ; utilisez 7 ou 8 pour terminer."
            )
        return json.loads(f.read_text(encoding="utf8"))

    def write(name, rows):
        with (root / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    ecarts = []
    tests = []

    def verifier(nom, x, y):
        a, b = np.asarray(x), np.asarray(y)
        ok = (
            a.shape == b.shape
            and np.isfinite(a).all()
            and np.allclose(a, b, rtol=1e-8, atol=1e-10)
        )
        tests.append(
            dict(
                controle=nom,
                statut="OK" if ok else "ÉCART",
                maximum=float(np.max(abs(a - b))) if a.shape == b.shape else "taille",
            )
        )
        if not ok:
            ecarts.append(nom)

    sim = read("sensibilite_chainage")["resultats"]
    if len(sim) != 12:
        raise ValueError("Relancer la simulation (3)")
    for r, o in zip(sim, refs["sensibilite_chainage"]["resultats"]):
        keys = [
            "rapport_risques_moyens",
            "sensibilite_plis",
            "delta",
            "erreur_type_delta",
        ]
        if any(r[k] != o[k] for k in ("plan", "K", "lambda_fixe")):
            raise ValueError("Plan différent")
        verifier(
            f"{r['plan']} K={r['K']} lambda={r['lambda_fixe']}",
            [r[k] for k in keys],
            [o[k] for k in keys],
        )
    write("simulation", sim)
    if not figures_seules:
        rows = []
        m = read("reproduction_mtr_bench")
        if len(m) != 10:
            raise ValueError("Mulan incomplet : relancer 4.")
        for d in m:
            v = np.array(d["pair_obs"])
            t = np.array(d["pair_pred"])
            o = next(
                x for x in refs["reproduction_mtr_bench"] if x["dataset"] == d["dataset"]
            )
            w = int(sum(v > 0))
            se = v.std(ddof=1) / np.sqrt(len(v))
            verifier(
                d["dataset"],
                [v.mean(), se, t.mean(), w, d["ridge_chain"], *v, *t],
                [
                    o["d_obs"],
                    o["d_obs_se"],
                    o["d_pred"],
                    o["pairs_chain_worse"],
                    o["ridge_chain"],
                    *o["pair_obs"],
                    *o["pair_pred"],
                ],
            )
            rows.append(
                dict(
                    dataset=d["dataset"],
                    pairs=len(v),
                    excess_x1000=v.mean() * 1000,
                    descriptive_se_x1000=se * 1000,
                    diagnostic_x1000=t.mean() * 1000,
                    worse=w,
                    ridge=d["ridge_chain"],
                )
            )
        write("mulan", rows)
        total = sum(r["worse"] for r in rows)
        pairs = sum(r["pairs"] for r in rows)
        verifier("Bilan Mulan", [total, pairs], [80, 94])
    rng = np.random.default_rng(81461)
    archive = refs["synthese_kiva"]
    out = []
    sens = []
    for order, target in [
        ("montant_duree", "term_in_months"),
        ("duree_montant", "loan_amount"),
    ]:
        for n in (300, 1000, 3000, 10000):

            def tirages(i):
                rr = sorted(
                    [r for r in read(f"kiva_consolide_{n}_{i}") if r["order"] == order],
                    key=lambda r: r["rep"],
                )
                if [r["rep"] for r in rr] != list(range(5 if i else 20)):
                    raise ValueError("Kiva incomplet : relancer 5.")
                return rr

            rr = tirages(0)

            def series(model, metric="mse_log"):
                return np.array([r["metrics"][model][target][metric] for r in rr])

            if n == 3000 and not figures_seules:
                alt = tirages(1)
                val = np.mean(
                    [r["metrics"]["ST_gbm"][target]["mse_log"] for r in alt]
                    / series("ST_gbm")[:5]
                )
                sens.append([target, val])
                verifier(
                    "Rythme " + target,
                    val,
                    (
                        0.8884737730990637
                        if target == "term_in_months"
                        else 0.9242290716900983
                    ),
                )
            for model in [
                "naive",
                "ST_ols",
                "ST_ridge",
                "ST_gbm",
                "chain_ols",
                "chain_ridge",
                "chain_gbm",
                "chain_gbm_lin",
                "chain_true_ols",
            ]:
                ref = {"chain_ridge": "ST_ridge", "chain_gbm": "ST_gbm"}.get(
                    model, "ST_ols"
                )
                v = series(model)
                ratio = v / series(ref)
                ix = rng.integers(0, len(rr), (10000, len(rr)))
                lo, hi = np.quantile(ratio[ix].mean(axis=1), [0.025, 0.975])
                a = next(
                    x
                    for x in archive
                    if (x["target"], x["model"], x["n"]) == (target, model, n)
                )
                mae = series(model, "mae_units").mean()
                rmse = series(model, "rmse_units").mean()
                verifier(
                    f"{target} {n} {model}",
                    [v.mean(), ratio.mean(), lo, hi, mae, rmse],
                    [
                        a["mse_log"],
                        a["ratio_mean"],
                        *a["ratio_boot_ci95"],
                        a["mae_units"],
                        a["rmse_units"],
                    ],
                )
                out.append(
                    dict(
                        target=target,
                        n=n,
                        model=model,
                        reference=ref,
                        mse_log=v.mean(),
                        ratio=ratio.mean(),
                        low=lo,
                        high=hi,
                        mae=mae,
                        rmse=rmse,
                    )
                )
    write("kiva", out)
    if figures_seules:
        write("comparaison_figures", tests)
        figures(base, source, rapide, ecarts)
        return len(ecarts)
    diagnostic = read("diagnostic_stabilite")
    case = next(
        d
        for d in diagnostic
        if d["order"] == "duree_montant" and d["n"] == 10000 and d["rep"] == 4
    )
    verifier(
        "Diagnostic A",
        [case["ratio_inverse"], case["ratio_svd"]],
        [114.47789719415324, 114.47793081464663],
    )
    if not rapide:
        hist = read("reproduction_kiva_paper")
        for order, arr in refs["reproduction_kiva_paper"].items():
            if len(hist[order]) != 4:
                raise ValueError("Campagne A incomplète : relancer 9.")
            for r, a in zip(hist[order], arr):
                verifier(
                    "A " + order + " " + str(a["n"]),
                    [
                        r["n"],
                        *r["chain_ols_cv"],
                        *r["chain_ridge_cv"],
                        *r["chain_gbm_gbm"],
                    ],
                    [
                        a["n"],
                        *a["chain_ols_cv"],
                        *a["chain_ridge_cv"],
                        *a["chain_gbm_gbm"],
                    ],
                )
    write("comparaison", tests)
    figures(base, source, rapide, ecarts)
    mode = (
        "Vérification sur archives" if rapide else "Réentraînement sur données brutes"
    )
    doc = [
        """<!doctype html><html lang="fr"><meta charset="utf-8"><title>Reproduction | Chaînage</title>
    <style>body{max-width:950px;margin:4% auto;padding:1em;font:16px/1.55 system-ui;color:#15374b}h2{margin-top:2em;border-top:2px solid #168474;padding-top:.6em}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{border:1px solid #b9cdd3;padding:.45em;text-align:right}th{background:#15374b;color:white}tr:nth-child(even){background:#eef7f7}td:first-child,th:first-child{text-align:left}img{max-width:100%}a{color:#106b68}@media print{tr,img,h2{break-inside:avoid}h2{break-after:avoid}}</style>""",
        f"<h1>{mode}</h1>",
    ]
    doc.append(
        "<p>"
        + (
            "Simulation relancée. Mulan, Kiva et historique A : sorties archivées, sans nouvel apprentissage."
            if rapide
            else "Calculs locaux comparés aux archives de référence."
        )
        + "</p>"
    )
    doc.append(
        f'<b>{len(ecarts)} écart(s) sur {len(tests)} contrôles. Mulan : {total}/{pairs} paires défavorables.</b> <a href="resultats/comparaison.csv">Détail des écarts</a>'
    )
    if ecarts:
        doc.append("<p>À examiner : " + html.escape(", ".join(ecarts)) + "</p>")
    doc.append(
        "<p>ST : ajustement séparé. OLS : moindres carrés ordinaires. GBM : boosting. Pour les ratios chaîne/ST, une valeur supérieure à 1 indique une perte plus élevée. Le tableau 1 du manuscrit est bibliographique.</p>"
    )

    def tableau(num, titre, colonnes, lignes):
        doc.append(f"<h2>{num}. {titre}</h2><table>")
        with (root / f"tableau_{num}.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.writer(f, delimiter=";")
            for i, row in enumerate([colonnes.split("|")] + lignes):
                w.writerow(row)
                tag = "td" if i else "th"
                doc.append(
                    "<tr>"
                    + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in row)
                    + "</tr>"
                )
        doc.append("</table>")

    tableau(
        2,
        "Risque et dispersion",
        "Plan|K|Pénalité|Ratio|Dispersion × 1000",
        [
            [
                r["plan"],
                r["K"],
                int(r["lambda_fixe"]),
                round(r["rapport_risques_moyens"], 3),
                round(1000 * r["sensibilite_plis"], 3),
            ]
            for r in sim
        ],
    )
    doc.append('<img src="figures/geometry.png" alt="Simulation">')
    labels = {"term_in_months": "Durée", "loan_amount": "Montant"}
    tableau(
        3,
        "Kiva - rapports et intervalles conditionnels à 95 %",
        "Cible|n|Chaîne|Ratio|Borne basse|Borne haute",
        [
            [
                labels[r["target"]],
                r["n"],
                r["model"],
                *[round(r[k], 4) for k in ["ratio", "low", "high"]],
            ]
            for r in out
            if r["model"] in ("chain_ols", "chain_ridge", "chain_gbm")
        ],
    )
    doc.append('<img src="figures/kiva_intervals.png" alt="Intervalles">')
    tableau(
        4,
        "Différences appariées × 1000",
        "Plan|K|Pénalité|Différence|Erreur type",
        [
            [
                r["plan"],
                r["K"],
                r["lambda_fixe"],
                round(1000 * r["delta"], 3),
                round(1000 * r["erreur_type_delta"], 3),
            ]
            for r in sim
        ],
    )
    tableau(
        5,
        "Mulan",
        "Jeu|Paires|Excès × 1000|ET descriptive × 1000|Trace × 1000|Défavorables|Ratio ridge",
        [
            [round(x, 4) if isinstance(x, float) else x for x in r.values()]
            for r in rows
        ],
    )
    tableau(
        6,
        "Erreurs des modèles séparés",
        "Cible|n|Modèle|EQM logarithmique",
        [
            [labels[r["target"]], r["n"], r["model"], round(r["mse_log"], 4)]
            for r in out
            if r["model"].startswith("ST_")
        ],
    )
    for i, t in enumerate(labels, 7):
        tableau(
            i,
            labels[t] + " à 10 000 prêts",
            "Modèle|EQM log|Erreur absolue moyenne|Racine EQM",
            [
                [
                    r["model"],
                    round(r["mse_log"], 4),
                    round(r["mae"], 2),
                    round(r["rmse"], 2),
                ]
                for r in out
                if r["target"] == t
                and r["n"] == 10000
                and r["model"] != "chain_true_ols"
            ],
        )
    doc.append(
        "<h2>Analyses complémentaires</h2><p>Rapport avec/sans rythme contractuel : "
        + ", ".join(f"{labels[t]} {v:.4f}" for t, v in sens)
        + f". Campagne A, montant, tirage 5 : inversion {case['ratio_inverse']:.4f}, SVD {case['ratio_svd']:.4f}.</p></html>"
    )
    (base / "bilan.html").write_text("\n".join(doc), encoding="utf8")
    print(
        mode,
        ":",
        total,
        "/",
        pairs,
        ";",
        len(ecarts),
        "écart(s). Ouvrir",
        base / "bilan.html",
    )
    return len(ecarts)


def figures(base, source, rapide, ecarts):
    from pathlib import Path
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FixedLocator, NullLocator

    dest = base / "figures"
    dest.mkdir(exist_ok=True)

    def rows(name):
        with (base / "resultats" / name).open() as f:
            return list(csv.DictReader(f))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#4a5157",
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "legend.frameon": False,
        }
    )
    cl = ["#174d6a", "#b55221", "#197464"]

    import hashlib, platform, datetime
    def empreinte(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()

    def save(fig, name, points, params, sources):
        with (dest / (name + ".csv")).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(points[0]))
            writer.writeheader()
            writer.writerows(points)
        if rapide and name == "kiva_intervals":
            fig.text(.99,.008,"Archived results",ha="right",fontsize=7,color="#814522")
        fig.savefig(dest / (name + ".png"), bbox_inches="tight", dpi=600, pad_inches=0.04)
        fig.savefig(
            dest / (name + ".pdf"),
            bbox_inches="tight",
            pad_inches=0.04,
            metadata={"CreationDate": None},
        )
        plt.close(fig)
        info = {
            "figure":name,
            "origine":"archives S1" if rapide and name=="kiva_intervals" else "calculs locaux",
            "export_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "python_export":platform.python_version(), "matplotlib":matplotlib.__version__,
            "dpi_png":600,"parametres":params,
            "sources_sha256": {f.name:empreinte(f) for f in sources},
            "export_sha256": {f.name:empreinte(f) for f in [dest/(name+ext) for ext in (".csv",".png",".pdf")]},
            "script_sha256":empreinte(Path(__file__)),
            "ecarts_du_bilan":ecarts,
        }
        (dest/(name+".json")).write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf8")
        print("Export :",dest/(name+".png"))

    sim = rows("simulation.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.9, 3.24))
    for j, (key, title, ticks) in enumerate(
        [
            ("rapport_risques_moyens", "Chain / separate risk", [1, 2, 5, 10, 20, 30]),
            (
                "sensibilite_plis",
                "Partition dispersion",
                [0.00003, 0.0001, 0.001, 0.01, 0.1, 0.3],
            ),
        ]
    ):
        a = ax[j]
        a.set_yscale("log")
        for i, plan in enumerate(["diffus", "concentre"]):
            for h, pen in enumerate([0, 10]):
                rr = [
                    r
                    for r in sim
                    if r["plan"] == plan and float(r["lambda_fixe"]) == pen
                ]
                a.plot(
                    range(3),
                    [float(r[key]) for r in rr],
                    color=cl[i],
                    marker=["o", "s"][h],
                    ms=5,
                    ls=["-", "--"][h],
                    lw=1.45,
                    mfc=["auto", "white"][h],
                    label=["Diffuse", "Concentrated"][i] + [" OLS", " ridge"][h],
                )
        a.set_xticks(range(3), ["2", "5", "10"])
        a.set_xlim(-0.15, 2.15)
        a.set_yticks(ticks, [f"{t:.5f}".rstrip("0").rstrip(".") for t in ticks])
        a.yaxis.set_minor_locator(NullLocator())
        a.set_title(title, pad=8)
        a.set_xlabel("Number of folds")
        a.grid(axis="y", alpha=0.21)
        if not j:
            a.axhline(1, ls=":", color="#222222", lw=0.9, zorder=0)
            a.set_ylim(0.80, 38)
    fig.subplots_adjust(left=0.07, bottom=0.27, right=0.99, top=0.89, wspace=0.36)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        ncol=4,
        loc="lower center",
        fontsize=8.5,
        columnspacing=1.5,
    )
    keep=["plan","K","lambda_fixe","rapport_risques_moyens","sensibilite_plis"]
    simfile=source/"sensibilite_chainage.json"
    save(fig, "geometry", [{key:r[key] for key in keep} for r in sim],
         json.loads(simfile.read_text(encoding="utf8"))["protocole"], [simfile])
    k = rows("kiva.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.9, 3.42), sharey=True)
    for j, t in enumerate(["term_in_months", "loan_amount"]):
        a = ax[j]
        a.axhline(1, ls="--", color="#333333", lw=1)
        for i, model in enumerate(["chain_ols", "chain_ridge", "chain_gbm"]):
            rr = [r for r in k if r["model"] == model and r["target"] == t]
            v, l, h = [
                np.array([float(r[key]) for r in rr])
                for key in ["ratio", "low", "high"]
            ]
            a.errorbar(
                np.arange(4) + 0.17 * (i - 1),
                v,
                yerr=[v - l, h - v],
                capsize=3,
                color=cl[i],
                fmt=["o", "s", "^"][i],
                ms=4.8,
                lw=1.3,
                label=["OLS", "Ridge", "Boosting"][i],
            )
        a.set_xticks(range(4), ["300", "1000", "3000", "10,000"])
        a.set_xlim(-0.45, 3.45)
        a.set_title(["Contractual term", "Recorded amount"][j], pad=7)
        a.set_xlabel("Training sample size")
        a.grid(axis="y", alpha=0.21)
    ax[0].set_ylabel("Chain / separate log-MSE")
    fig.subplots_adjust(left=0.1, bottom=0.26, right=0.995, top=0.9, wspace=0.12)
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=3, loc="lower center")
    keep=["target","n","model","reference","ratio","low","high"]
    points=[{key:r[key] for key in keep} for r in k if r["model"] in ("chain_ols","chain_ridge","chain_gbm")]
    files=[Path(__file__).with_name("references.json.gz")] if rapide else [source/f"kiva_consolide_{n}_0.json" for n in (300,1000,3000,10000)]
    save(fig,"kiva_intervals",points,dict(campagne="B",test=20000,seed_test=826,seed_train="20261012+n",tirages=20,bootstrap=10000,seed_bootstrap=81461,quantiles=[0.025,0.975],estimateur="moyenne des ratios par tirage"),files)


def local(base, refs, interactif):
    """Relire les sorties de 3 et 5. Aucune substitution par les archives."""
    source = base / "calculs"
    fichiers = ["sensibilite_chainage"] + [
        f"kiva_consolide_{n}_0" for n in (300, 1000, 3000, 10000)
    ]
    for nom in fichiers:
        f = source / (nom + ".json")
        if not f.exists():
            raise ValueError("Calcul local absent : " + nom + ". Choisissez G.")
        if nom.startswith("kiva"):
            n = int(nom.split("_")[2])
            lignes = json.loads(f.read_text(encoding="utf8"))
            if len(lignes) != 40 or any(
                r["n"] != n or r["interval_feature"] for r in lignes
            ):
                raise ValueError("Tirages Kiva B manquants ou incompatibles : " + nom + ". Choisissez G.")
    erreurs = bilan(base, source, refs, False, figures_seules=True)
    print("Figures locales :", base / "figures")
    print(erreurs, "écart(s). Voir complet/resultats/comparaison_figures.csv")
    if interactif:
        afficher(base, False)
    return 2 if erreurs else 0


def afficher(base, rapide):
    """Deux fenêtres séparées. La capture n'a lieu que sur demande."""
    import sys
    import datetime
    import hashlib
    import webbrowser
    dossier = base / "figures"
    noms = ["geometry", "kiva_intervals"]
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox
        from PIL import Image, ImageTk, ImageGrab
        if sys.platform == "win32":
            import ctypes
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except OSError:
                pass
        app = tk.Tk()
    except Exception as exc:
        print("Affichage Tk indisponible :", exc, "Ouvrez les PNG dans", dossier)
        for nom in noms:
            webbrowser.open((dossier / (nom + ".png")).resolve().as_uri())
        return
    app.withdraw()
    fenetres = []

    def ouvrir(i, nom):
        win = tk.Toplevel(app)
        fenetres.append(win)
        titre = ["Risque et dispersion", "Kiva : ratios et intervalles"][i]
        info = json.loads((dossier / (nom + ".json")).read_text(encoding="utf8"))
        origine = info["origine"]
        win.title(f"Figure {i+1} | {titre} | {origine}")
        win.resizable(False, False)
        with Image.open(dossier / (nom + ".png")) as im:
            facteur = min(1280/im.width, (app.winfo_screenwidth()-80)/im.width,
                          (app.winfo_screenheight()-215)/im.height)
            img = im.resize((int(im.width*facteur),int(im.height*facteur)),Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img, master=win)
        zone = tk.Label(win,image=photo,bd=0,highlightthickness=0,padx=0,pady=0)
        zone.photo = photo
        zone.pack()
        barre = ttk.Frame(win,padding=8)
        barre.pack(fill="x")
        statut = tk.StringVar(master=win,value=f"Figure {i+1} | {origine} | PNG 600 dpi et PDF enregistrés")
        if info["ecarts_du_bilan"]:
            statut.set("Écarts détectés : consulter le fichier de comparaison avant utilisation.")
        ttk.Label(win,textvariable=statut,padding=6).pack()

        def capture():
            # Capture de la zone visible uniquement, à la résolution de l'écran.
            x,y = zone.winfo_rootx(), zone.winfo_rooty()
            rect = (x,y,x+zone.winfo_width(),y+zone.winfo_height())
            try:
                image = ImageGrab.grab(bbox=rect,all_screens=True)
                lieu = dossier / "captures"
                lieu.mkdir(exist_ok=True)
                f = lieu / (nom + datetime.datetime.now().strftime("_%Y%m%d_%H%M%S_%f.png"))
                image.save(f)
                f.with_suffix(".json").write_text(json.dumps(dict(
                    type="Capture écran",resolution_px=image.size,
                    sha256=hashlib.sha256(f.read_bytes()).hexdigest(),source=info
                ),indent=2),encoding="utf8")
                statut.set("Capture enregistrée : captures/" + f.name)
            except Exception as e:
                messagebox.showerror("Capture",str(e)+"\nUtilisez Windows + Maj + S.",parent=win)

        def fermer():
            win.destroy()
            fenetres.remove(win)
            if not fenetres:
                app.quit()

        if sys.platform == "win32":
            ttk.Button(barre,text="Capturer le graphique",command=capture).pack(side="left")
        ttk.Button(barre,text="Ouvrir le dossier",command=lambda:webbrowser.open(dossier.resolve().as_uri())).pack(side="left",padx=8)
        ttk.Button(barre,text="Fermer",command=fermer).pack(side="right")
        ttk.Button(barre,text="Voir l’autre figure",command=lambda:fenetres[(fenetres.index(win)+1)%len(fenetres)].lift()).pack(side="right",padx=8)
        win.protocol("WM_DELETE_WINDOW",fermer)
        win.geometry(f"+{15+i*22}+{22+i*35}")

    for i,nom in enumerate(noms):
        ouvrir(i,nom)
    app.mainloop()
    app.destroy()
