import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from .foret import FORET, NOMS_TYPES
from .affichage import COULEURS_TYPES
from .cartes import SYMBOLES, charger_carte, sauvegarder_carte
from .terrain import creer_etat_terrain


def peindre(vegetation, ligne, colonne, type_terrain, taille):
    """Peint un carré de côté 2*taille-1 centré sur (ligne, colonne), en place."""
    hauteur, largeur = vegetation.shape
    l0, l1 = max(ligne - taille + 1, 0), min(ligne + taille, hauteur)
    c0, c1 = max(colonne - taille + 1, 0), min(colonne + taille, largeur)
    if l0 < l1 and c0 < c1:
        vegetation[l0:l1, c0:c1] = type_terrain


def editer_carte(vegetation):
    """Ouvre l'éditeur sur une copie de vegetation et renvoie la carte modifiée."""
    carte = vegetation.copy()
    outil = {"type": FORET, "taille": 1, "appui": False}
    fig, ax = plt.subplots(figsize=(9, 7))
    img = ax.imshow(COULEURS_TYPES[carte])

    def rafraichir():
        img.set_data(COULEURS_TYPES[carte])
        ax.set_title(f"Pinceau : {NOMS_TYPES[outil['type']]}, taille {outil['taille']}")
        fig.canvas.draw_idle()

    def peindre_sous_souris(event):
        if event.inaxes is not ax or event.xdata is None:
            return
        # xdata = colonne, ydata = ligne
        peindre(carte, int(round(event.ydata)), int(round(event.xdata)),
                outil["type"], outil["taille"])
        rafraichir()

    def au_clic(event):
        if event.button == 1:
            outil["appui"] = True
            peindre_sous_souris(event)

    def au_relachement(event):
        outil["appui"] = False

    def au_mouvement(event):
        if outil["appui"]:
            peindre_sous_souris(event)

    def a_la_touche(event):
        if event.key in SYMBOLES:
            outil["type"] = SYMBOLES[event.key]
        elif event.key == "+":
            outil["taille"] += 1
        elif event.key == "-":
            outil["taille"] = max(1, outil["taille"] - 1)
        rafraichir()

    fig.canvas.mpl_connect("button_press_event", au_clic)
    fig.canvas.mpl_connect("button_release_event", au_relachement)
    fig.canvas.mpl_connect("motion_notify_event", au_mouvement)
    fig.canvas.mpl_connect("key_press_event", a_la_touche)
    rafraichir()
    plt.show()
    return carte


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage : python -m terra_brusgiata.editeur ma_carte.txt")
        sys.exit(1)
    chemin = sys.argv[1]
    if os.path.exists(chemin):
        etat = charger_carte(chemin)
    else:
        hauteur = int(input("Nombre de lignes : "))
        largeur = int(input("Nombre de colonnes : "))
        taille_case = float(input("Taille des cases (m) : "))
        forme = (hauteur, largeur)
        etat = creer_etat_terrain(np.full(forme, FORET, dtype=int),
                                  np.zeros(forme), taille_case)
    etat["vegetation"] = editer_carte(etat["vegetation"])
    sauvegarder_carte(chemin, etat)