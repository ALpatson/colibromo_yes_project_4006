"""
Crée une version légère du splat pour le téléphone.
- garde les gaussiennes les plus importantes (opacité x taille)
- supprime les reflets (f_rest) : la couleur de base (f_dc) suffit sur mobile
"""

import os

import numpy as np
from plyfile import PlyData, PlyElement

ENTREE = r"web\splats\colibrimo_splat_v3.ply"
SORTIE = r"web\splats\colibrimo_splat_mobile.ply"
NB_GARDES = 250_000

# Propriétés gardées (lues par leur nom, pas par leur ordre)
GARDER = [
    "x",
    "y",
    "z",
    "f_dc_0",
    "f_dc_1",
    "f_dc_2",
    "opacity",
    "scale_0",
    "scale_1",
    "scale_2",
    "rot_0",
    "rot_1",
    "rot_2",
    "rot_3",
]

print("Lecture de", ENTREE, "...")
v = PlyData.read(ENTREE)["vertex"].data
print("Gaussiennes au départ :", len(v))

# Importance = opacité réelle x volume
#  - opacity est stockée en "logit" : la sigmoïde la ramène entre 0 et 1
#  - scale_* est stockée en logarithme : exp(somme) = volume de l'ellipsoïde
opacite = 1 / (1 + np.exp(-v["opacity"]))
volume = np.exp(v["scale_0"] + v["scale_1"] + v["scale_2"])
importance = opacite * volume

# Indices des NB_GARDES gaussiennes les plus importantes
nb = min(NB_GARDES, len(v))
garder = np.argsort(importance)[-nb:]

# Nouveau tableau avec seulement les propriétés utiles
nouveau = np.empty(nb, dtype=[(nom, "f4") for nom in GARDER])
for nom in GARDER:
    nouveau[nom] = v[nom][garder]

PlyData([PlyElement.describe(nouveau, "vertex")], text=False).write(SORTIE)


print("Gaussiennes gardées :", nb)
print(
    "Taille :",
    round(os.path.getsize(ENTREE) / 1e6, 1),
    "Mo ->",
    round(os.path.getsize(SORTIE) / 1e6, 1),
    "Mo",
)
