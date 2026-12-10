import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.animation import FuncAnimation
import numpy as np
from .foret import VIDE, ARBRE, FEU, CENDRE, NOMS_TYPES

COULEURS_ETATS = [
    "#d2b48c",  # 0 : VIDE (brun clair)
    "#2e8b57",  # 1 : ARBRE (vert)
    "#ff4500",  # 2 : FEU (orange vif)
    "#3a3a3a",  # 3 : CENDRE (gris foncé)
]

COULEURS_TYPES = np.array([
    [0.23, 0.48, 0.84], # eau
    [0.62, 0.62, 0.62], # roche
    [0.33, 0.33, 0.33], # route
    [0.79, 0.84, 0.49], # prairie
    [0.48, 0.60, 0.23], # maquis
    [0.12, 0.42, 0.18], # forêt
    [0.85, 0.33, 0.31], # habitation
    [0.80, 0.66, 0.47], # pare-feu
])
COULEUR_EAU_LARGUEE = np.array([0.25, 0.55, 1.0])
COULEUR_FEU = np.array([1.0, 0.48, 0.0])
COULEUR_CENDRE = np.array([0.15, 0.15, 0.15])

LABELS_ETATS = [
    "Vide",
    "Arbre",
    "Feu",
    "Cendre",
]

###########################################

def afficher(grille, titre=""):
    cmap = ListedColormap(COULEURS_ETATS)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grille, cmap=cmap, vmin=0, vmax=3)
    ax.set_title(titre)
    ax.set_xticks([])
    ax.set_yticks([])

    patches = [
        Patch(facecolor=couleur, label=label)
        for couleur, label in zip(COULEURS_ETATS, LABELS_ETATS)
    ]
    ax.legend(
        handles=patches,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
    )

    fig.tight_layout()
    plt.show()

    
def animer(historique, interval=100):
    cmap = ListedColormap(COULEURS_ETATS)
    fig, ax = plt.subplots(figsize=(6, 6))
    img = ax.imshow(historique[0], cmap=cmap, vmin=0, vmax=3)
    titre = ax.set_title("Tour 0")
    ax.set_xticks([])
    ax.set_yticks([])

    patches = [
        Patch(facecolor=couleur, label=label)
        for couleur, label in zip(COULEURS_ETATS, LABELS_ETATS)
    ]
    ax.legend(
        handles=patches,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout()

    def _update(frame_idx):
        img.set_data(historique[frame_idx])
        titre.set_text(f"Tour {frame_idx}")
        return img, titre

    anim = FuncAnimation(fig, _update, frames=len(historique), interval=interval, blit=False)
    plt.show()
    return anim

###########################################

def afficher_foret_et_humidite(grille, humidite, titre=""):
    """Affiche la forêt à gauche et la carte d'humidité à droite avec colorbar."""
    cmap_foret = ListedColormap(["#d2b48c", "#2e8b57", "#ff4500", "#3a3a3a"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.imshow(grille, cmap=cmap_foret, vmin=0, vmax=3)
    ax1.set_title("Forêt")
    ax1.set_xticks([])
    ax1.set_yticks([])

    im_hum = ax2.imshow(humidite, cmap="Blues", vmin=0.0, vmax=1.0)
    ax2.set_title("Humidité")
    ax2.set_xticks([])
    ax2.set_yticks([])
    fig.colorbar(im_hum, ax=ax2, fraction=0.046, pad=0.04, label="Humidité")

    if titre:
        fig.suptitle(titre)
    fig.tight_layout()
    plt.show()

###########################################

def image_terrain(grille, vegetation):
    """Image RVB (hauteur, largeur, 3) : couleur du type, sauf feu et cendre."""
    image = COULEURS_TYPES[vegetation]      # indexation par tableau : COPIE
    image[grille == FEU] = COULEUR_FEU
    image[grille == CENDRE] = COULEUR_CENDRE
    return image


def legende_terrain(ax):
    """Légende des 7 types, du feu et de la cendre, à droite de la carte."""
    patches = [
        Patch(facecolor=COULEURS_TYPES[t], label=NOMS_TYPES[t])
        for t in range(len(NOMS_TYPES))
    ]
    patches.append(Patch(facecolor=COULEUR_FEU, label="feu"))
    patches.append(Patch(facecolor=COULEUR_CENDRE, label="cendre"))
    ax.legend(handles=patches, loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=False)

################################################################

def afficher_relief(altitude, titre="Relief"):
    """Relief avec palette 'terrain', courbes de niveau et barre en mètres."""
    fig, ax = plt.subplots(figsize=(7, 6))
    img = ax.imshow(altitude, cmap="terrain")
    if np.ptp(altitude) > 0:
        ax.contour(altitude, colors="black", linewidths=0.5)
    fig.colorbar(img, ax=ax, label="Altitude (m)")
    ax.set_title(titre)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    plt.show()


def dessiner_terrain(ax, grille, vegetation, titre="", altitude=None):
    """Dessine le terrain sur ax et renvoie l'image créée."""
    img = ax.imshow(image_terrain(grille, vegetation))
    if altitude is not None and np.ptp(altitude) > 0:
        ax.contour(altitude, colors="black", linewidths=0.4)
        h, l = grille.shape
        ax.set_xlim(-0.5, l - 0.5)     # contour modifie les limites : on les refixe
        ax.set_ylim(h - 0.5, -0.5)
    ax.set_title(titre)
    ax.set_xticks([])
    ax.set_yticks([])
    return img


def animer_terrain(historique, vegetation, intervalle=50, altitude=None):
    """Rejoue un historique sur le terrain. La végétation ne change jamais."""
    fig, ax = plt.subplots(figsize=(8, 6))
    img = dessiner_terrain(ax, historique[0], vegetation, altitude=altitude)
    titre = ax.set_title("Tour 0")
    legende_terrain(ax)
    fig.subplots_adjust(right=0.8)

    def mise_a_jour(i):
        img.set_data(image_terrain(historique[i], vegetation))
        titre.set_text(f"Tour {i}")
        return img, titre

    anim = FuncAnimation(fig, mise_a_jour, frames=len(historique),
                         interval=intervalle, blit=False)
    plt.show()
    return anim

def image_partie(resultat, i):
    """Image du tour i : terrain, feu, cendre et eau larguée."""
    image = image_terrain(resultat["historique"][i], resultat["vegetations"][i])
    eau = resultat["humidites"][i] - resultat["humidites"][0]
    opacite = np.clip(eau, 0, 1)[:, :, np.newaxis] * 0.7
    return (1 - opacite) * image + opacite * COULEUR_EAU_LARGUEE

def animer_partie(resultat, altitude=None, intervalle=50):
    """Rejoue une partie complète, budget restant dans le titre."""
    historique = resultat["historique"]
    fig, ax = plt.subplots(figsize=(8, 6))
    img = ax.imshow(image_partie(resultat, 0))
    titre = ax.set_title("")
    ax.set_xticks([])
    ax.set_yticks([])
    if altitude is not None:
        ax.contour(altitude, colors="black", linewidths=0.3)
    legende_terrain(ax)
    fig.subplots_adjust(right=0.8)

    def mise_a_jour(i):
        img.set_data(image_partie(resultat, i))
        titre.set_text(f"Tour {i} — budget : {resultat['budgets'][i]}")
        return img, titre

    anim = FuncAnimation(fig, mise_a_jour, frames=len(historique),
                         interval=intervalle, blit=False)
    plt.show()
    return anim