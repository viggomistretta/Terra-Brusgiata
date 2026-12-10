import numpy as np

import json

from terra_brusgiata.foret import EAU, ROUTE
from terra_brusgiata.jeu import score, POIDS_HABITATION
from terra_brusgiata.cartes import ecrire_vegetation
from terra_brusgiata.scenarios import charger_scenario, jouer_scenario

from .jeu import (
    ARBRE,
    FEU,
    HABITATION,
    MAX_ACTIONS_PAR_TOUR,
    REGLES,
    creer_etat_terrain,
    jouer,
    simuler,
    valider_action,
)

def test_habitation_protegee_ne_brule_pas():
    veg = np.full((1, 3), HABITATION, dtype=int)
    etat = creer_etat_terrain(veg, np.zeros((1, 3)), 100.0)
    etat["grille"][0, 0] = FEU
    etat["protection"][0, 1] = 5
    historique = simuler(etat, np.random.default_rng(0), p_base=1.0)
    assert historique[-1][0, 1] == ARBRE

def test_parefeu_trop_proche_refuse():
    etat = petit_etat(tour=5)
    etat["grille"][0, 0] = ARBRE          # on retire le feu du coin
    etat["grille"][5, 5] = FEU
    assert "trop proche" in valider_action(etat, ("parefeu", 5, 7), 10)
    assert valider_action(etat, ("parefeu", 5, 8), 10) is None

def test_budget_decompte_et_refus_gratuit():
    etat = petit_etat(hauteur=30, largeur=30)
    etat["grille"][15, 15] = FEU

    def strat(etat, budget, tour):
        return [("eau", 1, 1)] if tour == 5 else []

    res = jouer(etat, strat, np.random.default_rng(0), budget=10, p_base=0.6)
    assert res["budget_restant"] == 10 - REGLES["eau"]["cout"]

def test_jamais_plus_de_5_actions():
    etat = petit_etat()
    def strat(etat, budget, tour):
        return [("contre_feu", 0, c) for c in range(8)] if tour == 5 else []
    res = jouer(etat, strat, np.random.default_rng(0), budget=100)
    ok = [j for j in res["journal"] if j[0] == 5 and j[2] == "ok"]
    assert len(ok) <= MAX_ACTIONS_PAR_TOUR

def test_strategie_qui_plante():
    def cassee(etat, budget, tour):
        raise RuntimeError("boum")
    res = jouer(petit_etat(), cassee, np.random.default_rng(0), budget=10)
    assert any("erreur" in j[2] for j in res["journal"])

def test_score_petite_carte():
    veg = np.array([[FORET, HABITATION, ROUTE],
                    [PAREFEU, FORET, EAU]])
    etat = creer_etat_terrain(veg, np.zeros((2, 3)), 100.0)
    # 1 (forêt) + 20 (habitation) + 1 (forêt) ; route, eau, pare-feu = 0
    assert score(etat) == 1 + POIDS_HABITATION + 1
    etat["grille"][0, 0] = CENDRE
    assert score(etat) == POIDS_HABITATION + 1


def test_scenario_charge_et_gain_nul(tmp_path):
    veg = np.full((8, 8), FORET, dtype=int)
    ecrire_vegetation(str(tmp_path / "carte.txt"), veg, 100.0)
    scenario = {
        "titre": "test", "carte": "carte.txt", "foyers": [[4, 4]],
        "vent": {"angle": 0, "force": 0.5}, "p_base": 0.6,
        "budget": 20, "max_tours": 200, "graine": 3,
    }
    chemin = tmp_path / "s.json"
    chemin.write_text(json.dumps(scenario), encoding="utf-8")

    etat, params = charger_scenario(str(chemin))
    assert etat["grille"][4, 4] == FEU
    assert params["graine"] == 3

    res = jouer_scenario(str(chemin), ne_rien_faire)
    assert res["gain"] == 0