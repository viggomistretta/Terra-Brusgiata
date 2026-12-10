import os
import numpy as np
from .foret import EAU, ROCHE, ROUTE, PRAIRIE, MAQUIS, FORET, HABITATION
from .terrain import creer_etat_terrain

SYMBOLES = {"~": EAU, "^": ROCHE, "=": ROUTE, ".": PRAIRIE,
            "m": MAQUIS, "T": FORET, "H": HABITATION}
TYPES_VERS_SYMBOLES = {type_: symbole for symbole, type_ in SYMBOLES.items()}


def lire_vegetation(chemin):
    """Lit un fichier de carte. Renvoie (vegetation, taille_case)."""
    taille_case = None
    lignes = []
    with open(chemin, encoding="utf-8") as fichier:
        for numero, ligne in enumerate(fichier, start=1):
            ligne = ligne.rstrip()
            if not ligne.strip():
                continue
            if ligne.startswith("#"):
                contenu = ligne[1:].strip()
                if contenu.startswith("taille_case"):
                    try:
                        taille_case = float(contenu.split("=")[1])
                    except (IndexError, ValueError):
                        raise ValueError(f"{chemin}, ligne {numero} : taille_case illisible")
                    if taille_case <= 0:
                        raise ValueError(f"{chemin}, ligne {numero} : taille_case doit être > 0")
                continue
            if lignes and len(ligne) != len(lignes[0]):
                raise ValueError(f"{chemin}, ligne {numero} : longueur {len(ligne)} "
                                 f"au lieu de {len(lignes[0])}")
            ligne_types = []
            for colonne, symbole in enumerate(ligne, start=1):
                if symbole not in SYMBOLES:
                    raise ValueError(f"{chemin}, ligne {numero}, colonne {colonne} : "
                                     f"symbole inconnu {symbole!r}")
                ligne_types.append(SYMBOLES[symbole])
            lignes.append(ligne_types)
    if taille_case is None:
        raise ValueError(f"{chemin} : '# taille_case = <nombre>' est obligatoire")
    if not lignes:
        raise ValueError(f"{chemin} : la carte est vide")
    return np.array(lignes, dtype=int), taille_case


def ecrire_vegetation(chemin, vegetation, taille_case, titre=""):
    with open(chemin, "w", encoding="utf-8") as fichier:
        for ligne_titre in titre.splitlines():
            fichier.write(f"# {ligne_titre}\n")
        fichier.write(f"# taille_case = {float(taille_case)}\n")
        for ligne in vegetation:
            fichier.write("".join(TYPES_VERS_SYMBOLES[int(t)] for t in ligne) + "\n")


def chemin_altitude(chemin):
    base, _ = os.path.splitext(chemin)
    return base + "_altitude.csv"


def lire_altitude(chemin):
    return np.loadtxt(chemin, delimiter=",", ndmin=2)


def ecrire_altitude(chemin, altitude):
    np.savetxt(chemin, altitude, delimiter=",", fmt="%.1f")


def charger_carte(chemin):
    """Charge une carte et son relief s'il existe, renvoie un état prêt à simuler."""
    vegetation, taille_case = lire_vegetation(chemin)
    chemin_alt = chemin_altitude(chemin)
    if os.path.exists(chemin_alt):
        altitude = lire_altitude(chemin_alt)
        if altitude.shape != vegetation.shape:
            raise ValueError(f"{chemin_alt} : relief {altitude.shape} "
                             f"≠ carte {vegetation.shape}")
    else:
        altitude = np.zeros(vegetation.shape)
    return creer_etat_terrain(vegetation, altitude, taille_case)


def sauvegarder_carte(chemin, etat, titre=""):
    ecrire_vegetation(chemin, etat["vegetation"], etat["taille_case"], titre)
    ecrire_altitude(chemin_altitude(chemin), etat["altitude"])