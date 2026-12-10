import numpy as np
import pytest

from terra_brusgiata.foret import (
    VIDE, ARBRE, FEU, CENDRE,
    FORET, HABITATION, PAREFEU,
)
from terra_brusgiata.terrain import creer_etat_terrain
from terra_brusgiata.jeu import (
    REGLES,
    MAX_ACTIONS_PAR_TOUR,
    DELAI_INTERVENTION,
    valider_action,
    appliquer_action,
    jouer,
    ne_rien_faire,
)
from terra_brusgiata.foret import simuler

REGLES = {
    "parefeu":    {"cout": 1},
    "eau":        {"cout": 6, "humidite": 0.9},   # zone de 3 x 3 cases
    "contre_feu": {"cout": 1},
    "protection": {"cout": 3, "duree": 15},
}
MAX_ACTIONS_PAR_TOUR = 5
DELAI_INTERVENTION = 5    # premier tour où l'on peut agir
DISTANCE_SECURITE = 3     # distance minimale au feu pour creuser un pare-feu
EVAPORATION = 0.1         # part de l'humidité ajoutée qui s'évapore à chaque tour
POIDS_HABITATION = 20



def _bornes(ligne, colonne, demi, hauteur, largeur):
    """Tranches (lignes, colonnes) du carré centré sur la case, de demi-côté
    `demi`, rognées aux bords de la carte."""
    l0, l1 = max(0, ligne - demi), min(hauteur, ligne + demi + 1)
    c0, c1 = max(0, colonne - demi), min(largeur, colonne + demi + 1)
    return slice(l0, l1), slice(c0, c1)


def feu_a_proximite(grille, ligne, colonne, rayon):
    """True s'il y a une case en feu à moins de `rayon` cases (diagonales
    comprises), c'est-à-dire dans le carré de côté 2*rayon - 1 centré sur la case."""
    hauteur, largeur = grille.shape
    zone = grille[_bornes(ligne, colonne, rayon - 1, hauteur, largeur)]
    return bool(np.any(zone == FEU))

def valider_action(etat, action, budget):
    """Renvoie None si l'action est permise, sinon un message expliquant
    la raison du refus."""
    # 1. forme de l'action
    if not isinstance(action, tuple) or len(action) != 3:
        return f"action mal formée : {action!r} (attendu : (nom, ligne, colonne))"
    nom, ligne, colonne = action

    # 2. nom connu
    if nom not in REGLES:
        return f"action inconnue : {nom!r}"

    # 3. case dans la carte
    grille = etat["grille"]
    hauteur, largeur = grille.shape
    if not (isinstance(ligne, (int, np.integer)) and isinstance(colonne, (int, np.integer))):
        return f"coordonnées non entières : ({ligne!r}, {colonne!r})"
    if not (0 <= ligne < hauteur and 0 <= colonne < largeur):
        return f"case ({ligne}, {colonne}) hors de la carte"

    # 4. délai d'intervention
    if etat["tour"] < DELAI_INTERVENTION:
        return (f"trop tôt : tour {etat['tour']}, "
                f"intervention possible à partir du tour {DELAI_INTERVENTION}")

    # 5. budget
    cout = REGLES[nom]["cout"]
    if budget < cout:
        return f"budget insuffisant : {nom} coûte {cout}, il reste {budget}"

    # 6. conditions propres à chaque action
    vegetation = etat["vegetation"][ligne, colonne]
    intacte = grille[ligne, colonne] == ARBRE

    if nom == "parefeu":
        if not intacte:
            return f"case ({ligne}, {colonne}) non combustible ou déjà touchée par le feu"
        if vegetation == HABITATION:
            return f"case ({ligne}, {colonne}) : pas de pare-feu sur une habitation"
        if feu_a_proximite(grille, ligne, colonne, DISTANCE_SECURITE):
            return f"case ({ligne}, {colonne}) trop proche du feu"
    elif nom == "contre_feu":
        if not intacte:
            return f"case ({ligne}, {colonne}) non combustible ou déjà touchée par le feu"
        if vegetation == HABITATION:
            return f"case ({ligne}, {colonne}) : pas de contre-feu sur une habitation"
    elif nom == "protection":
        if vegetation != HABITATION or not intacte:
            return f"case ({ligne}, {colonne}) n'est pas une habitation intacte"
    # "eau" : aucune condition particulière

    return None

def appliquer_action(etat, action):
    """Applique une action SUPPOSÉE VALIDE. Modifie etat en place."""
    nom, ligne, colonne = action

    if nom == "parefeu":
        etat["vegetation"][ligne, colonne] = PAREFEU
        etat["grille"][ligne, colonne] = VIDE

    elif nom == "eau":
        hauteur, largeur = etat["grille"].shape
        zone = _bornes(ligne, colonne, 1, hauteur, largeur)       # 3 x 3
        etat["humidite"][zone] = np.maximum(etat["humidite"][zone],
                                            REGLES["eau"]["humidite"])

    elif nom == "contre_feu":
        etat["grille"][ligne, colonne] = FEU

    elif nom == "protection":
        etat["protection"][ligne, colonne] = REGLES["protection"]["duree"]



def ne_rien_faire(etat, budget, tour):
    """Stratégie de référence : aucune intervention."""
    return []



def jouer(etat, strategie, rng, budget, p_base=0.6, max_tours=1000):
    """Joue une partie complète. Modifie etat en place et renvoie le résultat."""
    humidite_base = etat["humidite"].copy()     # copie : etat["humidite"] va évoluer

    resultat = {
        "historique": [etat["grille"].copy()],
        "vegetations": [etat["vegetation"].copy()],
        "humidites": [etat["humidite"].copy()],
        "budgets": [budget],
        "journal": [],
    }

    while np.any(etat["grille"] == FEU) and etat["tour"] < max_tours:
        tour = etat["tour"]

        # 1. la stratégie joue, sur une COPIE de l'état
        try:
            actions = strategie(copy.deepcopy(etat), budget, tour)
            if not isinstance(actions, (list, tuple)):
                raise TypeError(f"la stratégie doit renvoyer une liste, pas {type(actions).__name__}")
        except Exception as erreur:
            actions = []
            resultat["journal"].append(
                (tour, None, f"erreur de la stratégie : {type(erreur).__name__}: {erreur}"))

        # 2. validation puis application, action par action
        acceptees = 0
        for action in actions:
            if acceptees >= MAX_ACTIONS_PAR_TOUR:
                message = f"refusée : déjà {MAX_ACTIONS_PAR_TOUR} actions acceptées ce tour"
            else:
                message = valider_action(etat, action, budget)
            if message is None:
                appliquer_action(etat, action)
                budget -= REGLES[action[0]]["cout"]
                acceptees += 1
                message = "ok"
            resultat["journal"].append((tour, action, message))

        # 3. le feu avance d'un tour
        etape(etat, rng, p_base=p_base)

        # 4. évaporation et usure des protections
        h = etat["humidite"]
        etat["humidite"] = humidite_base + (h - humidite_base) * (1 - EVAPORATION)
        etat["protection"] = np.maximum(etat["protection"] - 1, 0)

        resultat["historique"].append(etat["grille"].copy())
        resultat["vegetations"].append(etat["vegetation"].copy())
        resultat["humidites"].append(etat["humidite"].copy())
        resultat["budgets"].append(budget)

    resultat["budget_restant"] = budget
    return resultat

def resumer_journal(resultat):
    """Affiche les actions acceptées par type, puis les refus par raison."""
    acceptees = Counter()
    refus = Counter()
    for tour, action, message in resultat["journal"]:
        if message == "ok":
            acceptees[action[0]] += 1
        else:
            # on masque les coordonnées pour regrouper les raisons identiques
            refus[re.sub(r"\(\d+, \d+\)", "(l, c)", message)] += 1

    print("Actions acceptées :")
    for nom, n in acceptees.most_common():
        print(f"  {nom:12s} {n}")
    print("Actions refusées :")
    for raison, n in refus.most_common():
        print(f"  {n:4d} × {raison}")
    print(f"Budget restant : {resultat['budget_restant']}")

def petit_etat(hauteur=10, largeur=10, tour=0):
    """Forêt uniforme avec un feu au coin (0, 0), prête à jouer."""
    veg = np.full((hauteur, largeur), FORET, dtype=int)
    etat = creer_etat_terrain(veg, np.zeros((hauteur, largeur)), 100.0)
    etat["grille"][0, 0] = FEU
    etat["tour"] = tour
    return etat

def score(etat):
    """Points d'un état : 1 par case intacte, POIDS_HABITATION par habitation intacte."""
    intacte = etat["grille"] == ARBRE
    habitation = intacte & (etat["vegetation"] == HABITATION)
    autres = intacte & ~habitation
    return int(np.sum(autres) + POIDS_HABITATION * np.sum(habitation))

def strategie_cassee(etat, budget, tour):
    raise RuntimeError("boum")

res = jouer(etat, strategie_cassee, np.random.default_rng(0), budget=100)
print(res["journal"][0])