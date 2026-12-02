import numpy as np
import pytest
from terra_brusgiata.foret import facteur_pente
from terra_brusgiata.terrain import (
    colline, 
    relief_collines, 
    plan_incline, 
    lisser, 
    relief_aleatoire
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