import time
import matplotlib.pyplot as plt
import numpy as np
from .foret import (ARBRE, FEU, PRAIRIE, MAQUIS, FORET, HABITATION, NOMS_TYPES,
                    INFLAMMABILITE, CENDRE, allumer_bord_gauche, creer_etat, creer_foret, simuler)
from .terrain import creer_etat_terrain


###########################################

def bilan(historique):
    """Calcule des indicateurs résumant le déroulement d'une simulation."""
    grille_init = historique[0]
    grille_fin = historique[-1]

    arbres_initiaux = int(np.sum(grille_init == ARBRE))
    arbres_brules = int(np.sum((grille_init == ARBRE) & (grille_fin == CENDRE)))

    if arbres_initiaux > 0:
        proportion_brulee = arbres_brules / arbres_initiaux
    else:
        proportion_brulee = 0.0

    duree_tours = max(len(historique) - 1, 0)
    max_feu_simultanee = max(int(np.sum(g == FEU)) for g in historique)

    return {
        "proportion_brulee": float(proportion_brulee),
        "duree_tours": int(duree_tours),
        "max_feu_simultanee": int(max_feu_simultanee),
        "arbres_initiaux": arbres_initiaux,
        "arbres_brules": arbres_brules,
    }


def experience(densite, n_repetitions, graine, hauteur=100, largeur=100, p_base=1.0):
    """Lance n_repetitions simulations et renvoie moyenne et écart-type de la proportion brûlée."""
    rng_graines = np.random.default_rng(graine)
    proportions = []

    for _ in range(n_repetitions):
        graine_foret = int(rng_graines.integers(0, 2**32 - 1))
        graine_feu = int(rng_graines.integers(0, 2**32 - 1))

        rng_foret = np.random.default_rng(graine_foret)
        rng_feu = np.random.default_rng(graine_feu)

        grille = creer_foret(hauteur, largeur, densite, rng_foret)
        allumer_bord_gauche(grille)
        etat = creer_etat(grille)
        historique = simuler(etat, rng_feu, p_base=p_base)
        proportions.append(bilan(historique)["proportion_brulee"])

    arr = np.array(proportions, dtype=float)
    ecart_type = float(np.std(arr, ddof=1)) if n_repetitions > 1 else 0.0
    return float(np.mean(arr)), ecart_type


def tracer_percolation(
    tailles=((100, 100),),
    n_repetitions=30,
    graine=42,
    p_base=1.0,
):
    """Trace la proportion brûlée en fonction de la densité et affiche le temps de calcul."""
    densites = np.round(np.arange(0.0, 1.0001, 0.02), 4)
    rng_tailles = np.random.default_rng(graine)

    fig, ax = plt.subplots(figsize=(8, 5))

    for hauteur, largeur in tailles:
        graine_taille = int(rng_tailles.integers(0, 2**32 - 1))
        t0 = time.perf_counter()

        moyennes = []
        ecarts_types = []
        for idx, d in enumerate(densites):
            moy, std = experience(
                densite=float(d),
                n_repetitions=n_repetitions,
                graine=graine_taille + idx,
                hauteur=hauteur,
                largeur=largeur,
                p_base=p_base,
            )
            moyennes.append(moy)
            ecarts_types.append(std)

        duree = time.perf_counter() - t0
        print(f"Grille {hauteur}x{largeur} ({n_repetitions} rép./point) : {duree:.2f} s")

        ax.errorbar(
            densites,
            moyennes,
            yerr=ecarts_types,
            fmt="-o",
            markersize=4,
            capsize=3,
            label=f"{hauteur}x{largeur} ({duree:.2f} s)",
        )

    ax.axvline(0.5927, color="crimson", linestyle="--", linewidth=1.2, label="Seuil théorique (~0,593)")
    ax.set_xlabel("Densité de la forêt")
    ax.set_ylabel("Proportion d'arbres brûlés")
    ax.set_title("Transition de percolation selon la densité")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plt.show()

###########################################

def proportion_brulee_type(type_terrain, n_graines=20, p_base=0.6, taille=100):
    """Proportion moyenne de cases brûlées sur une carte 100 % d'un type."""
    veg = np.full((taille, taille), type_terrain, dtype=int)
    proportions = []
    for graine in range(n_graines):
        etat = creer_etat_terrain(veg, np.zeros(veg.shape), 100.0)
        allumer_bord_gauche(etat["grille"])
        historique = simuler(etat, np.random.default_rng(graine), p_base=p_base)
        proportions.append(np.mean(historique[-1] == CENDRE))
    return float(np.mean(proportions)), float(np.std(proportions))

###########################################

if __name__ == "__main__":
    #tracer_percolation(
    #    tailles=((50, 50), (100, 100), (200, 200)),
    #    n_repetitions=30,
    #    graine=42,
    #    p_base=1.0,
    #)
    for t in (PRAIRIE, MAQUIS, FORET, HABITATION):
        moy, ecart = proportion_brulee_type(t)
        print(f"{NOMS_TYPES[t]:11s} p_eff = {0.6 * INFLAMMABILITE[t]:.2f} " "brûlé = {moy:.3f} ± {ecart:.3f}")

#######################################################

def progression_pente(pente, n_graines=10, p_base=0.6, taille=101, n_tours=30):
    """Q2.6 : progression moyenne (en cases) vers le haut et vers le bas."""
    veg = np.full((taille, taille), FORET, dtype=int)
    alt = plan_incline(veg.shape, pente, 100.0)
    centre = taille // 2
    hauts, bas = [], []
    for graine in range(n_graines):
        etat = creer_etat_terrain(veg, alt, 100.0)
        allumer(etat["grille"], centre, centre)
        hist = simuler(etat, np.random.default_rng(graine),
                       p_base=p_base, max_tours=n_tours)
        lignes = np.where((hist[-1] != ARBRE).any(axis=1))[0]
        hauts.append(centre - lignes.min())   # le haut = lignes décroissantes
        bas.append(lignes.max() - centre)
    return float(np.mean(hauts)), float(np.mean(bas))


def tableau_pentes(pentes=(0, 5, 10, 20)):
    print("pente |  haut |   bas")
    for p in pentes:
        h, b = progression_pente(p)
        print(f"{p:4d}° | {h:5.1f} | {b:5.1f}")


def comparer_depart_colline(n_graines=20, n_tours=40, p_base=0.6):
    """Q2.7 : surface brûlée selon que le feu démarre au pied ou au sommet."""
    veg = np.full((101, 101), FORET, dtype=int)
    alt = relief_collines(veg.shape, [(50, 50, 300.0, 12)])
    for nom, (l, c) in {"pied": (50, 14), "sommet": (50, 50)}.items():
        surfaces = []
        for graine in range(n_graines):
            etat = creer_etat_terrain(veg, alt, 100.0)
            allumer(etat["grille"], l, c)
            hist = simuler(etat, np.random.default_rng(graine),
                           p_base=p_base, max_tours=n_tours)
            surfaces.append(np.sum(hist[-1] != ARBRE))
        print(f"départ {nom:6s} : {np.mean(surfaces):7.1f} cases ± {np.std(surfaces):.1f}")


def comparer_lissages():
    """Q2.4 : relief aléatoire avec 1, 10 et 50 lissages."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, n in zip(axes, (1, 10, 50)):
        alt = relief_aleatoire((100, 100), 500.0, n, np.random.default_rng(0))
        ax.imshow(alt, cmap="terrain")
        ax.set_title(f"{n} lissage(s)")
    plt.show()


def demo_ajaccio():
    """Q3.6 : feu au nord d'Ajaccio, vent d'ouest de force 0,5."""
    from .cartes import charger_carte
    from .affichage import animer_terrain
    chemin = os.path.join(os.path.dirname(__file__), "golfe_ajaccio.txt")
    etat = charger_carte(chemin)
    etat["vent"] = vent_depuis_angle(0)
    etat["force_vent"] = 0.5
    allumer(etat["grille"], 45, 60)
    veg = etat["vegetation"]
    hist = simuler(etat, np.random.default_rng(1), p_base=0.6)
    brulees = np.sum((veg == HABITATION) & (hist[-1] == CENDRE))
    print(f"habitations brûlées : {brulees} / {np.sum(veg == HABITATION)}")
    return animer_terrain(hist, veg, altitude=etat["altitude"])


if __name__ == "__main__":
    tableau_pentes()
    comparer_depart_colline()
    for t in (PRAIRIE, MAQUIS, FORET, HABITATION):
        moy, ecart = proportion_brulee_type(t)
        print(f"{NOMS_TYPES[t]:11s} p_eff = {0.6 * INFLAMMABILITE[t]:.2f} "
              f"brûlé = {moy:.3f} ± {ecart:.3f}")