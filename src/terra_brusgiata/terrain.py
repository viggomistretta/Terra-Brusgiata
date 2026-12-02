import numpy as np

from .foret import ARBRE, VIDE, INFLAMMABILITE, creer_etat

# TABLE_INFLAMMABILITE[t] = inflammabilité du type t
TABLE_INFLAMMABILITE = np.array(
    [INFLAMMABILITE[t] for t in range(len(INFLAMMABILITE))], dtype=float
)


def grille_depuis_vegetation(vegetation):
    """Grille d'états initiale : ARBRE sur les cases combustibles, VIDE ailleurs."""
    vegetation = np.asarray(vegetation, dtype=int)
    combustible = TABLE_INFLAMMABILITE[vegetation] > 0
    return np.where(combustible, ARBRE, VIDE).astype(int)


def creer_etat_terrain(vegetation, altitude, taille_case):
    """État complet à partir d'une carte de végétation, d'un relief et de la taille des cases (en mètres)."""
    vegetation = np.asarray(vegetation, dtype=int)
    altitude = np.asarray(altitude, dtype=float)
    if altitude.shape != vegetation.shape:
        raise ValueError(
            f"altitude {altitude.shape} et végétation {vegetation.shape} "
            "n'ont pas la même forme"
        )
    etat = creer_etat(grille_depuis_vegetation(vegetation))
    etat["vegetation"] = vegetation.copy()
    etat["altitude"] = altitude.copy()
    etat["taille_case"] = float(taille_case)
    return etat