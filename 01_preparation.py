# Les données peuvent aussi être placées manuellement aux mêmes emplacements.
from pathlib import Path
import hashlib, json, urllib.request, shutil
import pandas as pd, numpy as np
from types import SimpleNamespace


def obtenir(url, wanted, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Vérification :", path.name, flush=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, tmp.open(
                "wb"
            ) as out:
                shutil.copyfileobj(resp, out)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != wanted:
                raise ValueError("Version différente de celle de l'étude")
            tmp.replace(path)
        except Exception as e:
            raise RuntimeError(
                f"{e}. Source : {url} ; emplacement attendu : {path}"
            ) from e
    if hashlib.sha256(path.read_bytes()).hexdigest() != wanted:
        raise ValueError(
            f"Fichier différent : {path}. Déplacez-le puis relancez. SHA-256 attendu : {wanted}"
        )


def preparer(base, refs, choix="tout"):
    data = base / "donnees"
    if choix != "kiva":
        for x in refs["provenance_mulan"]:
            obtenir(x["url"], x["sha256"], data / "mtr" / x["name"])
    if choix == "mulan":
        return
    k = refs["provenance_kiva"]
    a = SimpleNamespace(
        csv=data / "kiva_loans.csv",
        out=base / "prepares",
        provenance=base / "prep.json",
    )
    obtenir(k["dataset_url"], k["sha256"], a.csv)
    d = pd.read_csv(a.csv)
    n0 = len(d)
    req = [
        "loan_amount",
        "term_in_months",
        "sector",
        "country",
        "repayment_interval",
        "borrower_genders",
        "partner_id",
    ]
    miss = d[req].isna().any(axis=1)
    d0 = d.loc[~miss].copy()
    pos = (d0.loan_amount > 0) & (d0.term_in_months > 0)
    d = d0.loc[pos].copy()
    d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y", errors="coerce")
    g = d.borrower_genders.str.split(", ")
    d["log_nb"] = np.log(g.str.len())
    d["share_female"] = g.apply(lambda x: np.mean([s == "female" for s in x]))
    d["len_use"] = np.log1p(d["use"].fillna("").str.len())
    d["month"] = d.date.dt.month.astype(str)
    d["partner_id"] = d.partner_id.astype(int).astype(str)
    info = {
        "raw_rows": n0,
        "missing_rows": int(miss.sum()),
        "nonpositive_rows": int((~pos).sum()),
        "invalid_dates": int(d.date.isna().sum()),
        "clean_rows": len(d),
        "training2014": int((d.date.dt.year == 2014).sum()),
        "test2015": int((d.date.dt.year == 2015).sum()),
        "unique_loan_ids": int(d.id.nunique()),
        "duplicate_loan_ids": int(d.id.duplicated().sum()),
        "sha256": hashlib.sha256(a.csv.read_bytes()).hexdigest(),
        "dataset_url": "https://raw.githubusercontent.com/mileslucey/kiva_etl/master/Resources/kiva_loans.csv",
        "descriptive2014": d.loc[
            d.date.dt.year == 2014, ["loan_amount", "term_in_months"]
        ]
        .describe()
        .to_dict(),
    }
    a.provenance.write_text(json.dumps(info, indent=2, ensure_ascii=True))
    a.out.mkdir(exist_ok=True, parents=True)
    cols = [
        "id",
        "sector",
        "country",
        "partner_id",
        "repayment_interval",
        "log_nb",
        "share_female",
        "len_use",
        "month",
        "loan_amount",
        "term_in_months",
    ]
    for year, name in [(2014, "train"), (2015, "test")]:
        d.loc[d.date.dt.year == year, cols].to_csv(
            a.out / (name + ".csv.gz"), index=False
        )

    for x in ("clean_rows", "training2014", "test2015", "unique_loan_ids"):
        if info[x] != k[x]:
            raise ValueError("Écart de préparation : " + x)
    print(
        "Prêts retenus :",
        len(d),
        "dont",
        info["training2014"],
        "pour 2014 et",
        info["test2015"],
        "pour 2015.",
    )
