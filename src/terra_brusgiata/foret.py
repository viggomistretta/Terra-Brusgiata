import numpy as np
import math

VIDE = 0    # Sol nu, ne brûle pas
ARBRE = 1   # Végétation intacte, peut s'enflammer
FEU = 2     # En train de brûler
CENDRE = 3  # Déjà brûlé, ne brûle plus

EAU = 0         #Mer, lac, rivière
ROCHE = 1       #Sol minéral nu
ROUTE = 2       #Route
PRAIRIE = 3     #Herbe, cultures
MAQUIS = 4      #Maquis, broussailles
FORET = 5       #Forêt
HABITATION = 6  #Zone bâtie
PAREFEU = 7     # Case débroussaillée par les secours

NOMS_TYPES = {
    EAU: "eau",
    ROCHE: "roche",
    ROUTE: "route",
    PRAIRIE: "prairie",
    MAQUIS: "maquis",
    FORET: "forêt",
    HABITATION: "habitation",
    PAREFEU: "pare-feu",
}

INFLAMMABILITE = {
    EAU: 0.0,
    ROCHE: 0.0,
    ROUTE: 0.0,
    PRAIRIE: 0.7,
    MAQUIS: 1.3,
    FORET: 1.0,
    HABITATION: 0.4,
    PAREFEU: 0.0,
}

HAUTEUR = 100
LARGEUR = 100

COEF_PENTE = 0.078   # par degré (Alexandridis et al., 2008)

###########################################

def creer_foret(hauteur, largeur, densite, rng):
    """Renvoie une grille où chaque case est ARBRE avec une probabilité densite, VIDE sinon."""
    grille = rng.random((hauteur, largeur))
    return np.where(grille < densite, ARBRE, VIDE).astype(int)


def allumer(grille, ligne, colonne):
    """Allume le feu à la case (ligne, colonne) si c'est un ARBRE, sinon ne fait rien."""
    """Modifie la grille en place, car cela évite de créer une nouvelle grille et permet de conserver l'état actuel de la simulation."""
    if grille[ligne, colonne] == ARBRE:
        grille[ligne, colonne] = FEU

def allumer_bord_gauche(grille):
    """Enflame tous les arbres de la première colonne"""
    """Modifie la grille en place, car cela évite de créer une nouvelle grille et permet de conserver l'état actuel de la simulation."""
    grille[:, 0] = np.where(grille[:, 0] == ARBRE, FEU, grille[:, 0])

###########################################

def compter(grille):
    compte = {
        "vide": np.sum(grille == VIDE),
        "arbre": np.sum(grille == ARBRE),
        "feu": np.sum(grille == FEU),
        "cendre": np.sum(grille == CENDRE)
    }
    return compte

###########################################

def voisins(ligne, colonne, hauteur, largeur):
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    resultat = []

    for dr, dc in offsets:
        l, c = ligne + dr, colonne + dc
        if 0 <= l < hauteur and 0 <= c < largeur:
            resultat.append([l, c])

    return resultat

###########################################

def etape_deterministe(grille):
    lignes = len(grille)
    colonnes = len(grille[0]) if lignes > 0 else 0
    nouvelle_grille = grille.copy()

    for l in range(lignes):
        for c in range(colonnes):
            if grille[l, c] == FEU:
                nouvelle_grille[l, c] = CENDRE
            elif grille[l, c] == ARBRE:
                for vl, vc in voisins(l, c, lignes, colonnes):
                    if grille[vl, vc] == FEU:
                        nouvelle_grille[l, c] = FEU
                        break

    return nouvelle_grille

def simuler_deterministe(grille):
    courante = grille.copy()
    tours = 0

    while np.any(courante == FEU):
        courante = etape_deterministe(courante)
        tours += 1

    return courante, tours

###########################################

def creer_etat(grille):
    """Construit et renvoie le dictionnaire d'état à partir d'une grille."""
    return {
        "grille": grille,
        "taille_case": 1.0,
        "vegetation": np.full(grille.shape, FORET, dtype=int),
        "altitude": np.zeros(grille.shape, dtype=float),
        "protection": np.zeros(grille.shape, dtype=int),
        "humidite": np.zeros(grille.shape, dtype=float),
        "vent": (0.0, 0.0),
        "force_vent": 0.0,
        "tour": 0,
    }

def etape(etat, rng, p_base=0.6):
    """Fait avancer la simulation d'un tour en intégrant l'humidité et le vent."""
    ancienne = etat["grille"]
    nouvelle = ancienne.copy()
    humidite = etat["humidite"]
    vegetation = etat["vegetation"]
    altitude = etat["altitude"]
    taille_case = etat["taille_case"]
    vent_dy, vent_dx = etat["vent"]
    force_vent = float(etat["force_vent"])
    hauteur, largeur = ancienne.shape

    for l, c in np.argwhere(ancienne == FEU):
        nouvelle[l, c] = CENDRE
        for vl, vc in voisins(l, c, hauteur, largeur):
            if (ancienne[vl, vc] == ARBRE and nouvelle[vl, vc] != FEU and protection[vl, vc] == 0):
                dy = float(vl - l)
                dx = float(vc - c)
                alignement = dy * vent_dy + dx * vent_dx
                facteur_vent = 1.0 + force_vent * alignement
                dz = altitude[vl, vc] - altitude[l, c]       # cible - feu
                p = (p_base
                     * INFLAMMABILITE[vegetation[vl, vc]]
                     * (1.0 - humidite[vl, vc])
                     * facteur_vent
                     * facteur_pente(dz, taille_case))
                p = float(np.clip(p, 0.0, 1.0))
                if rng.random() < p:
                    nouvelle[vl, vc] = FEU

    etat["grille"] = nouvelle
    etat["tour"] += 1




def simuler(etat, rng, p_base=0.6, max_tours=1000):
    historique = [etat["grille"].copy()]

    while np.any(etat["grille"] == FEU) and etat["tour"] < max_tours:
        etape(etat, rng, p_base=p_base)
        historique.append(etat["grille"].copy())

    return historique

###########################################

def humidite_uniforme(forme, valeur):
    """Renvoie une carte d'humidité constante égale à valeur."""
    return np.full(forme, float(valeur), dtype=float)


def humidite_aleatoire(forme, maxi, rng):
    """Renvoie une carte d'humidité aléatoire uniforme dans [0, maxi]."""
    return rng.random(forme) * float(maxi)


def humidite_riviere(forme, colonne, largeur_zone):
    """Renvoie une bande humide verticale centrée sur colonne.

    L'humidité vaut 1.0 sur la rivière puis décroît linéairement vers 0
    sur la demi-largeur de zone (largeur_zone / 2).
    """
    _, largeur = forme
    indices_col = np.arange(largeur, dtype=float)
    distance = np.abs(indices_col - float(colonne))
    demi_largeur = max(float(largeur_zone) / 2.0, 1e-9)
    profil_1d = np.clip(1.0 - (distance / demi_largeur), 0.0, 1.0)
    return np.broadcast_to(profil_1d, forme).copy()

###########################################

def vent_depuis_angle(angle_degres):
    """Convertit un angle en degrés en vecteur unitaire (dy, dx).

    0° correspond à la droite (0.0, 1.0) et 90° au haut (-1.0, 0.0)
    car l'axe des lignes (dy) est orienté vers le bas.
    """
    rad = np.deg2rad(angle_degres)
    dy = -float(np.sin(rad))
    dx = float(np.cos(rad))
    return (dy, dx)

def simuler_vent_variable(etat, rng, vent_au_tour, p_base=0.6, max_tours=1000):
    """Simule l'incendie en mettant à jour etat['vent'] à chaque tour."""
    historique = [etat["grille"].copy()]

    while np.any(etat["grille"] == FEU) and etat["tour"] < max_tours:
        etat["vent"] = vent_au_tour(etat["tour"])
        etape(etat, rng, p_base=p_base)
        historique.append(etat["grille"].copy())

    return historique

###########################################

def facteur_pente(dz, taille_case):
    """Facteur multiplicatif de la pente entre une case en feu et sa cible.

    dz : altitude(cible) - altitude(case en feu), en mètres (> 0 si le feu monte).
    """
    theta = math.degrees(math.atan(dz / taille_case))
    return math.exp(COEF_PENTE * theta)