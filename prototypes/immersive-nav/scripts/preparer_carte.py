"""
Prépare la carte de relocalisation :
pour chaque point 3D de COLMAP, on récupère les empreintes SIFT (descripteurs)
des images où il a été vu. Une photo du téléphone pourra ensuite être comparée
à cette carte pour retrouver sa position dans la pièce.
"""

import os
import sqlite3
import struct
import time
from collections import defaultdict

import numpy as np

MODELE = r"data\work\colmap_plus\sparse"
BASE = r"data\work\colmap_plus\database.db"
SORTIE = r"data\work\carte_relocalisation.npz"
MAX_PAR_POINT = 8  # empreintes gardées au maximum pour chaque point 3D

debut = time.time()

# ---------------------------------------------------------------------------
# 1. Lire points3D.bin
#    Format COLMAP, pour chaque point :
#    id (uint64), x y z (3 doubles), couleur (3 octets), erreur (double),
#    longueur de la track (uint64), puis la track : (image_id, index_point2D)
# ---------------------------------------------------------------------------
print("Lecture de points3D.bin ...")
positions = []  # coordonnées des points 3D
besoins = defaultdict(list)  # image_id -> [(index_point2D, numéro du point 3D)]

with open(os.path.join(MODELE, "points3D.bin"), "rb") as f:
    nb_points = struct.unpack("<Q", f.read(8))[0]
    for numero in range(nb_points):
        struct.unpack("<Q", f.read(8))  # id COLMAP (pas utile ici)
        positions.append(struct.unpack("<3d", f.read(24)))
        f.read(3)  # couleur
        f.read(8)  # erreur de reprojection
        longueur = struct.unpack("<Q", f.read(8))[0]
        track = np.frombuffer(f.read(8 * longueur), dtype="<u4").reshape(longueur, 2)

        # Au plus MAX_PAR_POINT observations, réparties sur toute la track
        if longueur > MAX_PAR_POINT:
            choix = np.linspace(0, longueur - 1, MAX_PAR_POINT).astype(int)
            track = track[choix]
        for image_id, index_2d in track:
            besoins[int(image_id)].append((int(index_2d), numero))

positions = np.array(positions, dtype=np.float32)
print(f"  {nb_points} points 3D, vus dans {len(besoins)} images")

# ---------------------------------------------------------------------------
# 2. Lire les descripteurs SIFT dans database.db
#    Table "descriptors" : image_id, rows (nb de points), cols (128), data (octets)
# ---------------------------------------------------------------------------
print("Lecture des descripteurs dans database.db ...")
connexion = sqlite3.connect(BASE)
curseur = connexion.execute("SELECT image_id, rows, cols, data FROM descriptors")

liste_desc = []
liste_points = []
for image_id, lignes, colonnes, donnees in curseur:
    if image_id not in besoins:
        continue
    tous = np.frombuffer(donnees, dtype=np.uint8).reshape(lignes, colonnes)
    paires = np.array(besoins[image_id])  # colonnes : index_2d, numéro du point 3D
    liste_desc.append(tous[paires[:, 0]])
    liste_points.append(paires[:, 1])
connexion.close()

descripteurs = np.concatenate(liste_desc)
point_de_chaque_desc = np.concatenate(liste_points).astype(np.int32)

# ---------------------------------------------------------------------------
# 3. Enregistrer la carte
# ---------------------------------------------------------------------------
np.savez_compressed(
    SORTIE, descripteurs=descripteurs, point=point_de_chaque_desc, positions=positions
)

print(f"  {len(descripteurs)} empreintes ({descripteurs.shape[1]} valeurs chacune)")
print(f"Carte enregistrée : {SORTIE} ({os.path.getsize(SORTIE) / 1e6:.1f} Mo)")
print(f"Durée : {time.time() - debut:.0f} s")
