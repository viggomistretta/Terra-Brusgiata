import copy
import json
import os

import numpy as np

from .foret import FEU, allumer, vent_depuis_angle
from .cartes import charger_carte
from .jeu import jouer, ne_rien_faire, score


def charger_scenario(chemin):
    """Renvoie (etat, parametres) : l'état prêt à jouer, foyers allumés et
    vent réglé, et un dictionnaire avec titre, p_base, budget, max_tours, graine."""
    with open(chemin, encoding="utf-8") as fichier:
        donnees = json.load(fichier)

    # la carte est relative au dossier du scénario, pas au dossier courant
    chemin_carte = os.path.join(os.path.dirname(chemin), donnees["carte"])
    etat = charger_carte(chemin_carte)

    for ligne, colonne in donnees["foyers"]:
        allumer(etat["grille"], ligne, colonne)
        if etat["grille"][ligne, colonne] != FEU:
            raise ValueError(f"{chemin} : le foyer ({ligne}, {colonne}) "
                             "n'est pas sur une case combustible")

    etat["vent"] = vent_depuis_angle(donnees["vent"]["angle"])
    etat["force_vent"] = float(donnees["vent"]["force"])

    parametres = {
        "titre": donnees.get("titre", ""),
        "p_base": donnees["p_base"],
        "budget": donnees["budget"],
        "max_tours": donnees.get("max_tours", 1000),
        "graine": donnees["graine"],
    }
    return etat, parametres

def jouer_scenario(chemin, strategie):
    """Joue le scénario avec la stratégie et avec ne_rien_faire.
    Renvoie le résultat de la première partie, plus score, score_reference,
    gain et etat_final."""
    etat, params = charger_scenario(chemin)
    etat_reference = copy.deepcopy(etat)     # AVANT de jouer : jouer modifie etat

    resultat = jouer(etat, strategie, np.random.default_rng(params["graine"]),
                     params["budget"], params["p_base"], params["max_tours"])
    score_strategie = score(etat)

    jouer(etat_reference, ne_rien_faire, np.random.default_rng(params["graine"]),
          params["budget"], params["p_base"], params["max_tours"])
    score_reference = score(etat_reference)

    resultat["score"] = score_strategie
    resultat["score_reference"] = score_reference
    resultat["gain"] = score_strategie - score_reference
    resultat["etat_final"] = etat
    return resultat