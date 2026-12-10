import numpy as np
import pytest

from terra_brusgiata.cartes import lire_vegetation, charger_carte, sauvegarder_carte
from terra_brusgiata.editeur import peindre
from terra_brusgiata.foret import (
    EAU, ROCHE, ROUTE, PRAIRIE, MAQUIS, FORET,
    HABITATION, VIDE, ARBRE, FEU, CENDRE,
    facteur_pente, simuler, allumer,
)
from terra_brusgiata.terrain import (
    colline, relief_collines, plan_incline, lisser, relief_aleatoire,
    grille_depuis_vegetation, creer_etat_terrain,
)



def test_colline_sommet_et_forme():
    alt = colline((41, 41), 20, 20, 300.0, 5)
    assert alt.shape == (41, 41)
    assert alt[20, 20] == pytest.approx(300.0)
    assert alt.max() == alt[20, 20]


def test_relief_collines_somme():
    a = colline((30, 30), 10, 10, 100.0, 4)
    b = colline((30, 30), 20, 20, 50.0, 3)
    assert np.allclose(relief_collines((30, 30), [(10, 10, 100.0, 4), (20, 20, 50.0, 3)]), a + b)


def test_plan_incline_angle_et_sens():
    alt = plan_incline((50, 50), 10.0, 100.0)
    dz = alt[10, 7] - alt[11, 7]                # case du haut moins case du bas
    assert dz > 0                               # monte vers le haut de la carte
    assert facteur_pente(dz, 100.0) == pytest.approx(facteur_pente(
        100.0 * np.tan(np.radians(10.0)), 100.0))
    assert np.all(alt[:, 0] == alt[:, -1])      # pas de pente horizontale


def test_lisser_constant_inchange_et_forme():
    alt = np.full((10, 12), 42.0)
    assert np.allclose(lisser(alt), alt)
    assert lisser(np.random.default_rng(0).random((10, 12))).shape == (10, 12)


def test_relief_aleatoire_bornes_et_graine():
    a = relief_aleatoire((40, 40), 250.0, 10, np.random.default_rng(1))
    b = relief_aleatoire((40, 40), 250.0, 10, np.random.default_rng(1))
    assert a.min() == pytest.approx(0.0) and a.max() == pytest.approx(250.0)
    assert np.array_equal(a, b)

def test_grille_depuis_vegetation():
    veg = np.arange(7).reshape(1, 7)
    attendu = [[VIDE, VIDE, VIDE, ARBRE, ARBRE, ARBRE, ARBRE]]
    assert np.array_equal(grille_depuis_vegetation(veg), attendu)


@pytest.mark.parametrize("type_", [EAU, ROCHE, ROUTE])
def test_non_combustible_ne_brule_jamais(type_):
    veg = np.full((10, 10), type_, dtype=int)
    etat = creer_etat_terrain(veg, np.zeros((10, 10)), 100.0)
    etat["grille"][5, 5] = FEU
    hist = simuler(etat, np.random.default_rng(0), p_base=1.0)
    for g in hist:
        assert not np.any(g == ARBRE)
    assert np.sum(hist[-1] == CENDRE) == 1


def test_facteur_pente():
    assert facteur_pente(0.0, 100.0) == pytest.approx(1.0)
    assert facteur_pente(10.0, 100.0) > 1
    assert facteur_pente(-10.0, 100.0) < 1
    for dz in (-50.0, 3.0, 40.0):
        assert facteur_pente(dz, 100.0) * facteur_pente(-dz, 100.0) == pytest.approx(1.0)


def test_feu_monte_plus_vite_qu_il_descend():
    veg = np.full((61, 61), FORET, dtype=int)
    alt = plan_incline(veg.shape, 10, 100.0)
    haut = bas = 0
    for graine in range(5):
        etat = creer_etat_terrain(veg, alt, 100.0)
        allumer(etat["grille"], 30, 30)
        hist = simuler(etat, np.random.default_rng(graine), p_base=0.6, max_tours=15)
        lignes = np.where((hist[-1] != ARBRE).any(axis=1))[0]
        haut += 30 - lignes.min()
        bas += lignes.max() - 30
    assert haut > bas


def test_generateurs_de_relief():
    c = colline((21, 21), 10, 10, 300.0, 5)
    assert c[10, 10] == pytest.approx(300.0)
    assert c.max() == c[10, 10]
    assert np.allclose(lisser(np.full((5, 5), 7.0)), 7.0)
    r = relief_aleatoire((30, 30), 500.0, 10, np.random.default_rng(0))
    assert r.min() == pytest.approx(0.0) and r.max() == pytest.approx(500.0)


def test_aller_retour_carte(tmp_path):
    rng = np.random.default_rng(1)
    veg = rng.integers(0, 7, size=(8, 12))
    alt = np.round(rng.random((8, 12)) * 500, 1)
    etat = creer_etat_terrain(veg, alt, 50.0)
    chemin = str(tmp_path / "carte.txt")
    sauvegarder_carte(chemin, etat, titre="test")
    etat2 = charger_carte(chemin)
    assert np.array_equal(etat2["vegetation"], veg)
    assert np.allclose(etat2["altitude"], alt)
    assert etat2["taille_case"] == 50.0


def _ecrire(tmp_path, texte):
    chemin = tmp_path / "c.txt"
    chemin.write_text(texte, encoding="utf-8")
    return str(chemin)


def test_lire_vegetation_erreurs(tmp_path):
    with pytest.raises(ValueError):   # symbole inconnu
        lire_vegetation(_ecrire(tmp_path, "# taille_case = 10\nTTX\n"))
    with pytest.raises(ValueError):   # mauvaise longueur
        lire_vegetation(_ecrire(tmp_path, "# taille_case = 10\nTTT\nTT\n"))
    with pytest.raises(ValueError):   # taille_case absente
        lire_vegetation(_ecrire(tmp_path, "TTT\nTTT\n"))


def test_carte_sans_relief_altitude_nulle(tmp_path):
    chemin = _ecrire(tmp_path, "# taille_case = 10\nTTT\n.m.\n")
    assert np.all(charger_carte(chemin)["altitude"] == 0)


def test_peindre_bords_et_coins():
    veg = np.zeros((10, 10), dtype=int)
    peindre(veg, 0, 0, FORET, 3)
    peindre(veg, 9, 9, FORET, 3)
    peindre(veg, -2, 5, FORET, 2)       # centre hors carte : pas d'erreur
    assert np.sum(veg == FORET) >= 18
    veg2 = np.zeros((10, 10), dtype=int)
    peindre(veg2, 5, 5, FORET, 2)
    assert np.sum(veg2 == FORET) == 9   # carré 3x3


def test_route_horizontale_arrete_le_feu():
    veg = np.full((20, 20), MAQUIS, dtype=int)
    veg[10, :] = ROUTE
    etat = creer_etat_terrain(veg, np.zeros((20, 20)), 100.0)
    allumer(etat["grille"], 5, 5)
    final = simuler(etat, np.random.default_rng(0), p_base=1.0)[-1]
    assert np.all(final[11:] == ARBRE)
    assert np.all(final[:10] == CENDRE)


def test_route_diagonale_arrete_le_feu_en_von_neumann():
    veg = np.full((20, 20), MAQUIS, dtype=int)
    idx = np.arange(20)
    veg[idx, idx] = ROUTE
    etat = creer_etat_terrain(veg, np.zeros((20, 20)), 100.0)
    allumer(etat["grille"], 2, 15)       # au-dessus de la diagonale (colonne > ligne)
    final = simuler(etat, np.random.default_rng(0), p_base=1.0)[-1]
    assert np.all(final[np.tril_indices(20, -1)] == ARBRE)
    assert np.all(final[np.triu_indices(20, 1)] == CENDRE)