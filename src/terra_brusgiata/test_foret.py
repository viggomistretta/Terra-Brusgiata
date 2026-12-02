import numpy as np
from terra_brusgiata.foret import (
    VIDE,
    ARBRE,
    FEU,
    CENDRE,
    creer_foret,
    allumer,
    allumer_bord_gauche,
    compter,
    voisins,
    simuler_deterministe,
    creer_etat,
    etape,
    simuler,
    humidite_uniforme,
)


def test_feu_isole_s_eteint():
    grille = np.full((5, 5), VIDE, dtype=int)
    grille[2, 2] = FEU
    etat = creer_etat(grille)
    historique = simuler(etat, np.random.default_rng(0))
    assert compter(historique[-1])["feu"] == 0
    assert compter(historique[-1])["cendre"] == 1


def test_coin_a_deux_voisines():
    assert len(voisins(0, 0, 5, 5)) == 2
    assert len(voisins(0, 4, 5, 5)) == 2
    assert len(voisins(4, 0, 5, 5)) == 2
    assert len(voisins(4, 4, 5, 5)) == 2


def test_cendre_reste_cendre():
    grille = np.array(
        [
            [CENDRE, FEU, ARBRE],
            [ARBRE, CENDRE, VIDE],
            [VIDE, ARBRE, CENDRE],
        ],
        dtype=int,
    )
    masque_cendre = grille == CENDRE
    etat = creer_etat(grille)
    historique = simuler(etat, np.random.default_rng(123), p_base=0.8)

    for g in historique:
        assert np.all(g[masque_cendre] == CENDRE)


def test_p_base_1_sans_humidite_ni_vent_egale_deterministe():
    rng_foret = np.random.default_rng(10)
    grille = creer_foret(12, 12, 0.7, rng_foret)
    allumer_bord_gauche(grille)

    grille_det, _ = simuler_deterministe(grille)

    etat = creer_etat(grille)
    historique = simuler(etat, np.random.default_rng(99), p_base=1.0)
    assert np.array_equal(historique[-1], grille_det)


def test_p_base_0_aucun_arbre_ne_brule():
    grille = np.full((6, 6), ARBRE, dtype=int)
    grille[3, 3] = FEU
    arbres_initiaux = grille == ARBRE

    etat = creer_etat(grille)
    historique = simuler(etat, np.random.default_rng(7), p_base=0.0)
    assert np.all(historique[-1][arbres_initiaux] == ARBRE)


def test_humidite_1_aucun_arbre_ne_brule():
    grille = np.full((6, 6), ARBRE, dtype=int)
    grille[3, 0] = FEU
    arbres_initiaux = grille == ARBRE

    etat = creer_etat(grille)
    etat["humidite"] = humidite_uniforme(grille.shape, 1.0)

    historique = simuler(etat, np.random.default_rng(7), p_base=1.0)
    assert np.all(historique[-1][arbres_initiaux] == ARBRE)


def test_force_vent_1_ne_progresse_pas_contre_le_vent():
    grille = np.full((7, 7), ARBRE, dtype=int)
    grille[3, 3] = FEU

    etat = creer_etat(grille)
    # Vent poussant vers la droite (dy=0, dx=1) avec force maximale 1.0
    etat["vent"] = (0.0, 1.0)
    etat["force_vent"] = 1.0

    historique = simuler(etat, np.random.default_rng(21), p_base=1.0)
    finale = historique[-1]

    # Aucune case strictement à gauche de la colonne 3 n'a brûlé
    assert np.all(finale[:, :3] == ARBRE)


def test_meme_graine_meme_historique():
    grille_base = creer_foret(10, 10, 0.65, np.random.default_rng(55))
    allumer_bord_gauche(grille_base)

    etat1 = creer_etat(grille_base.copy())
    etat2 = creer_etat(grille_base.copy())

    hist1 = simuler(etat1, np.random.default_rng(777), p_base=0.6)
    hist2 = simuler(etat2, np.random.default_rng(777), p_base=0.6)

    assert len(hist1) == len(hist2)
    for g1, g2 in zip(hist1, hist2):
        assert np.array_equal(g1, g2)


def test_nombre_total_de_cases_constant():
    grille = creer_foret(10, 12, 0.6, np.random.default_rng(88))
    allumer(grille, 5, 5)
    etat = creer_etat(grille)

    historique = simuler(etat, np.random.default_rng(89), p_base=0.5)
    total_attendu = grille.size

    for g in historique:
        counts = compter(g)
        assert sum(counts.values()) == total_attendu


def test_grille_1x1():
    for etat_initial in (VIDE, ARBRE, FEU, CENDRE):
        grille = np.array([[etat_initial]], dtype=int)
        assert voisins(0, 0, 1, 1) == []
        historique = simuler(creer_etat(grille), np.random.default_rng(1))
        assert len(historique) >= 1
        assert historique[-1].shape == (1, 1)


def test_foret_sans_arbre():
    grille = creer_foret(8, 8, 0.0, np.random.default_rng(3))
    allumer_bord_gauche(grille)
    etat = creer_etat(grille)
    historique = simuler(etat, np.random.default_rng(4))
    assert len(historique) == 1
    assert compter(historique[0])["feu"] == 0
    assert compter(historique[0])["cendre"] == 0


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))