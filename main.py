"""Lanceur unique. Lancer python main.py, ou python main.py rapide."""

from pathlib import Path
import sys, os, importlib, subprocess, json, gzip, hashlib, traceback, venv, webbrowser
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.dont_write_bytecode = True
for x in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[x] = "1"
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")
MENU = """
CHAÎNAGE | Reproduction des expériences
  G   Calculer les deux figures sur cette machine puis les afficher
  F   Rouvrir les figures des calculs locaux, sans réentraînement
  R   Vérifier sur archives (conseillé pour commencer)
  1   Télécharger et préparer les données
  2   Contrôler les identités mathématiques
  3   Simuler les deux plans et les partitions
  4   Réentraîner Mulan (10 jeux)
  5   Réentraîner Kiva B et tester le rythme contractuel
  6   Générer le bilan à partir des calculs locaux complets
  7   Tout recalculer dans un nouveau dossier de travail
  8   Continuer le parcours complet (réutiliser les calculs terminés)
  9   Refaire la campagne historique Kiva A et son diagnostic
  0   Quitter
"""


def environnement():
    if not __debug__:
        raise RuntimeError("Retirez l’option -O de Python.")
    if sys.version_info[:2] not in [(3, 11), (3, 12), (3, 13)]:
        raise RuntimeError("Utilisez Python 3.12. Sous Windows : py -3.12 main.py")
    try:
        if all(
            version(n) == v
            for n, v in [
                ("numpy", "2.3.5"),
                ("scipy", "1.17.0"),
                ("pandas", "2.2.3"),
                ("scikit-learn", "1.8.0"),
            ]
        ) and tuple(map(int, version("matplotlib").split(".")[:2])) >= (3, 8):
            return
    except PackageNotFoundError:
        pass
    dest = ROOT / ".venv"
    exe = dest / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.prefix) == dest:
        raise RuntimeError("Installation incomplète. Renommez .venv puis réessayez.")
    if not exe.exists():
        print(
            "Installation automatique dans .venv. Connexion Internet nécessaire.",
            flush=True,
        )
        venv.create(dest, with_pip=True)
    check = [str(exe), "-c", "import numpy,scipy,pandas,sklearn,matplotlib"]
    if subprocess.call(check, stderr=subprocess.DEVNULL) != 0:
        subprocess.run(
            [str(exe), "-m", "pip", "install", "-r", "requirements.txt"], check=True
        )
    raise SystemExit(subprocess.call([str(exe), "main.py", *sys.argv[1:]]))


def charger(n):
    return importlib.import_module(next(ROOT.glob(f"{n:02}_*.py")).stem)


def lancer(c, interactif):
    import datetime

    raw = Path("references.json.gz").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "2d3b620a29e7636a50a8fbfd39151a8f517361c36ca37350f0c319c419b0f87a"
    ):
        raise ValueError("Références modifiées. Réextraire le ZIP.")
    refs = json.loads(gzip.decompress(raw))
    rapide = c in ("r", "rapide")
    if c == "f":
        return charger(6).local(ROOT / "complet", refs, interactif)
    if c == "7" and Path("complet").exists():
        dest = "precedent_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        Path("complet").rename(dest)
        print("Travail précédent conservé :", dest)
    base = ROOT / ("rapide" if rapide else "complet")
    out = base / "calculs"
    out.mkdir(parents=True, exist_ok=True)
    run = "35" if c == "g" else "236" if rapide else "1234596" if c in ("7", "8", "complet") else c
    profil = dict(
        python=sys.version,
        packages={
            k: version(k)
            for k in ["numpy", "scipy", "scikit-learn", "pandas", "matplotlib"]
        },
        scripts={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in ROOT.glob("*.py")
        },
    )
    manifest = base / "environnement.json"
    if not rapide and manifest.exists() and json.loads(manifest.read_text()) != profil:
        raise RuntimeError(
            "Le code ou les versions ont changé. Choisissez 7 pour repartir dans un dossier neuf."
        )
    manifest.write_text(json.dumps(profil, indent=2))
    if c in ("4", "5", "9", "g"):
        charger(1).preparer(ROOT, refs, "mulan" if c == "4" else "kiva")
    for step in run:
        print(
            "\nÉtape "
            + step
            + " : "
            + {
                "1": "contrôler les sources et séparer 2014 de 2015",
                "2": "vérifier annulation, rang un et ridge",
                "3": "mesurer le risque et la dispersion",
                "4": "comparer les modèles sur les 94 paires",
                "5": "prédire la durée puis le montant",
                "6": "produire tableaux, figures et contrôles",
                "9": "examiner les instabilités de la campagne A",
            }[step],
            flush=True,
        )
        if step == "1":
            charger(1).preparer(ROOT, refs)
        if step == "2":
            charger(2).verifier(out)
        if step == "3":
            charger(3).main(out)
        if step == "4":
            charger(4).campagne(out, refs["provenance_mulan"])
        if step == "5":
            charger(5).campagne(ROOT / "prepares", out)
        if step == "9":
            charger(5).historique(ROOT / "donnees/kiva_loans.csv", out, charger(4))
        if step == "6":
            erreurs = charger(6).bilan(base, out, refs, rapide)
            if interactif:
                webbrowser.open((base / "bilan.html").as_uri())
                charger(6).afficher(base, rapide)
            return 2 if erreurs else 0
    if c == "g":
        return charger(6).local(base, refs, interactif)
    print("Étape terminée :", base)
    return 0


def main():
    environnement()
    interactif = len(sys.argv) == 1
    while True:
        c = (
            input(MENU + "Choix : ").strip().lower()
            if interactif
            else sys.argv[1].lower()
        )
        if c == "0":
            return 0
        if c not in (
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "complet",
            "r",
            "rapide",
            "g", "f",
        ):
            print(MENU)
            if not interactif:
                return 1
            continue
        try:
            status = lancer(c, interactif)
        except KeyboardInterrupt:
            print("Interruption. Pour reprendre les calculs terminés : option 8.")
            status = 130
        except Exception as e:
            Path("erreur.txt").write_text(traceback.format_exc(), encoding="utf8")
            print(
                "Arrêt :",
                e,
                "\nDétail dans erreur.txt. Après correction, reprendre avec 8 ou relancer le choix initial.",
            )
            status = 1
        if not interactif:
            return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        Path("erreur.txt").write_text(traceback.format_exc(), encoding="utf8")
        print("Démarrage impossible :", e, "\nConsultez le guide, puis erreur.txt.")
        sys.exit(1)
