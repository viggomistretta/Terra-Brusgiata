import os

import numpy as np

from .foret import (EAU, ROCHE, ROUTE, PRAIRIE, MAQUIS, FORET,
                    HABITATION, PAREFEU)
from .terrain import creer_etat_terrain

SYMBOLES = {
    "~": EAU,
    "^": ROCHE,
    "=": ROUTE,
    ".": PRAIRIE,
    "m": MAQUIS,
    "T": FORET,
    "H": HABITATION,
    "#": PAREFEU,
}

# Dictionnaire inverse, par compréhension de dictionnaire
TYPES_VERS_SYMBOLES = {type_: symbole for symbole, type_ in SYMBOLES.items()}



def lire_vegetation(chemin):
    """Lit un fichier de carte. Renvoie (vegetation, taille_case)."""
    taille_case = None
    lignes = []
    with open(chemin, encoding="utf-8") as fichier:
        for numero, ligne in enumerate(fichier, start=1):
            ligne = ligne.rstrip()
            if not ligne:
                continue
            if ligne.startswith("#"):
                contenu = ligne[1:].strip()
                if contenu.startswith("taille_case"):
                    try:
                        taille_case = float(contenu.split("=", 1)[1])
                    except (IndexError, ValueError):
                        raise ValueError(f"{chemin}, ligne {numero} : taille_case illisible")
                continue
            if lignes and len(ligne) != len(lignes[0]):
                raise ValueError(f"{chemin}, ligne {numero} : longueur {len(ligne)}, "
                                 f"attendu {len(lignes[0])}")
            rangee = []
            for colonne, symbole in enumerate(ligne, start=1):
                if symbole not in SYMBOLES:
                    raise ValueError(f"{chemin}, ligne {numero}, colonne {colonne} : "
                                     f"symbole inconnu {symbole!r}")
                rangee.append(SYMBOLES[symbole])
            lignes.append(rangee)
    if taille_case is None:
        raise ValueError(f"{chemin} : taille_case absente")
    if not lignes:
        raise ValueError(f"{chemin} : carte vide")
    return np.array(lignes, dtype=int), taille_case


def ecrire_vegetation(chemin, vegetation, taille_case, titre=""):
    """Écrit la carte au bon format."""
    with open(chemin, "w", encoding="utf-8") as fichier:
        if titre:
            fichier.write(f"# {titre}\n")
        fichier.write(f"# taille_case = {taille_case}\n")
        for ligne in vegetation:
            fichier.write("".join(TYPES_VERS_SYMBOLES[int(t)] for t in ligne) + "\n")


def chemin_altitude(chemin):
    """vallee.txt -> vallee_altitude.csv"""
    base, _ = os.path.splitext(chemin)
    return base + "_altitude.csv"


def lire_altitude(chemin):
    return np.loadtxt(chemin, delimiter=",", ndmin=2)


def ecrire_altitude(chemin, altitude):
    np.savetxt(chemin, altitude, fmt="%.1f", delimiter=",")


def charger_carte(chemin):
    """Charge une carte et son relief (nul s'il n'existe pas) : état prêt à simuler."""
    vegetation, taille_case = lire_vegetation(chemin)
    chemin_alt = chemin_altitude(chemin)
    if os.path.exists(chemin_alt):
        altitude = lire_altitude(chemin_alt)
        if altitude.shape != vegetation.shape:
            raise ValueError(f"{chemin_alt} : forme {altitude.shape}, "
                             f"attendu {vegetation.shape}")
    else:
        altitude = np.zeros(vegetation.shape)
    return creer_etat_terrain(vegetation, altitude, taille_case)


def sauvegarder_carte(chemin, etat, titre=""):
    """Sauvegarde la végétation et le relief d'un état."""
    ecrire_vegetation(chemin, etat["vegetation"], etat["taille_case"], titre)
    ecrire_altitude(chemin_altitude(chemin), etat["altitude"])