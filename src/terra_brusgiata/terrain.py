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

###########################################

def colline(forme, ligne, colonne, hauteur, rayon):
    """Colline en cloche (gaussienne) centrée sur (ligne, colonne)."""
    lignes = np.arange(forme[0])[:, np.newaxis]      # colonne (h, 1)
    colonnes = np.arange(forme[1])[np.newaxis, :]    # ligne   (1, l)
    d2 = (lignes - ligne) ** 2 + (colonnes - colonne) ** 2   # broadcasting -> (h, l)
    return hauteur * np.exp(-d2 / (2 * rayon ** 2))


def relief_collines(forme, collines):
    """Somme de collines données par une liste de (ligne, colonne, hauteur, rayon)."""
    altitude = np.zeros(forme, dtype=float)
    for ligne, colonne, hauteur, rayon in collines:   # boucle sur les collines, pas sur les cases
        altitude += colline(forme, ligne, colonne, hauteur, rayon)
    return altitude


def plan_incline(forme, pente_degres, taille_case):
    """Terrain qui monte vers le haut de la carte avec une pente constante."""
    lignes = np.arange(forme[0])[:, np.newaxis]
    dz = taille_case * np.tan(np.radians(pente_degres))   # dénivelé par case
    altitude = (forme[0] - 1 - lignes) * dz               # ligne 0 = point le plus haut
    return np.broadcast_to(altitude, forme).astype(float)  # astype => vraie copie


def lisser(altitude):
    """Moyenne de chaque case avec ses 4 voisines, sans boucle."""
    p = np.pad(altitude, 1, mode="edge")
    return (altitude + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 5


def relief_aleatoire(forme, amplitude, n_lissages, rng):
    """Bruit aléatoire lissé n_lissages fois, ramené entre 0 et amplitude."""
    altitude = rng.random(forme)
    for _ in range(n_lissages):
        altitude = lisser(altitude)
    mini, maxi = altitude.min(), altitude.max()
    if maxi - mini < 1e-12:
        return np.zeros(forme)
    return (altitude - mini) / (maxi - mini) * amplitude

