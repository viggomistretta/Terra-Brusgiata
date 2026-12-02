import numpy as np
from .foret import (
    creer_foret,
    allumer_bord_gauche,
    creer_etat,
    simuler,
    humidite_riviere,
    vent_depuis_angle,
)
from .affichage import animer

###########################################

def main() -> None:
    """Lance une démonstration visuelle de simulation de feu de forêt."""
    rng_foret = np.random.default_rng(42)
    rng_feu = np.random.default_rng(123)

    grille = creer_foret(100, 100, 0.7, rng_foret)
    allumer_bord_gauche(grille)

    etat = creer_etat(grille)
    etat["humidite"] = humidite_riviere(grille.shape, colonne=60, largeur_zone=12)
    etat["vent"] = vent_depuis_angle(0)  # vent vers la droite
    etat["force_vent"] = 0.3

    historique = simuler(etat, rng_feu, p_base=0.6)
    animer(historique, interval=80)