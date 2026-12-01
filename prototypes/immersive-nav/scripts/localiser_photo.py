"""
Localise une photo du téléphone dans la pièce reconstruite.
Usage : python scripts/localiser_photo.py data/input/photos_test/frigo.jpg
"""

import json
import sys

import cv2
import numpy as np
from PIL import Image

CARTE = r"data\work\carte_relocalisation.npz"
SCENE = r"data\work\entites.json"
SORTIE = r"data\work\relocalisation.json"
TAILLE_MAX = 1600  # on réduit la photo (les images de référence font ~1920 px)
RATIO_LOWE = 0.8  # test d'ambiguïté
MIN_INLIERS = 30  # en dessous : pas la bonne pièce

if len(sys.argv) < 2:
    print("Usage : python scripts/localiser_photo.py <photo.jpg>")
    sys.exit()
chemin_photo = sys.argv[1]

# ---------------------------------------------------------------------------
# 1. Photo + focale (EXIF)
# ---------------------------------------------------------------------------
photo = cv2.imread(
    chemin_photo, cv2.IMREAD_GRAYSCALE
)  # tient compte de la rotation EXIF
h, w = photo.shape
echelle = min(1.0, TAILLE_MAX / max(w, h))
photo = cv2.resize(
    photo, (round(w * echelle), round(h * echelle)), interpolation=cv2.INTER_AREA
)
h, w = photo.shape

focale_35 = (
    Image.open(chemin_photo).getexif().get_ifd(0x8769).get(0xA405)
)  # FocalLengthIn35mmFilm
if focale_35:
    f = float(focale_35) / 36.0 * max(w, h)  # 36 mm = largeur d'un capteur 24x36
    print(f"Focale EXIF : {focale_35} mm (équiv. 35 mm) -> {f:.0f} px")
else:
    f = (max(w, h) / 2) / np.tan(np.radians(70 / 2))
    print(f"Pas de focale EXIF : on suppose 70° de champ -> {f:.0f} px")
K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)

# ---------------------------------------------------------------------------
# 2. Points SIFT de la photo, convertis au format COLMAP (RootSIFT x 512)
# ---------------------------------------------------------------------------
sift = cv2.SIFT_create(nfeatures=8000)
points_cles, desc = sift.detectAndCompute(photo, None)
print(f"Points SIFT dans la photo : {len(points_cles)}")
if desc is None or len(desc) < 10:
    print("Trop peu de détails dans la photo (trop sombre ou floue ?)")
    sys.exit()
desc = desc / (desc.sum(axis=1, keepdims=True) + 1e-7)  # normalisation L1
desc = np.sqrt(desc)  # racine -> RootSIFT
desc = np.minimum(255, np.round(512 * desc)).astype(np.float32)

# ---------------------------------------------------------------------------
# 3. Comparaison avec la carte (FLANN)
# ---------------------------------------------------------------------------
carte = np.load(CARTE)
desc_carte = carte["descripteurs"].astype(np.float32)
point_carte = carte["point"]
positions = carte["positions"]

flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
voisins = flann.knnMatch(desc, desc_carte, k=2)

pts2d, pts3d = [], []
for paire in voisins:
    if len(paire) < 2:
        continue
    m, n = paire
    meme_point = point_carte[m.trainIdx] == point_carte[n.trainIdx]
    # accepté si clairement meilleur que le 2e voisin, ou si les deux désignent le même point 3D
    if m.distance < RATIO_LOWE * n.distance or meme_point:
        pts2d.append(points_cles[m.queryIdx].pt)
        pts3d.append(positions[point_carte[m.trainIdx]])
pts2d = np.array(pts2d, dtype=np.float64)
pts3d = np.array(pts3d, dtype=np.float64)
print(f"Correspondances candidates : {len(pts2d)}")

# ---------------------------------------------------------------------------
# 4. Position du téléphone (PnP + RANSAC)
# ---------------------------------------------------------------------------
resultat = {"photo": chemin_photo, "bonne_piece": False}
if len(pts2d) >= 6:
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d,
        pts2d,
        K,
        None,
        reprojectionError=8.0,
        iterationsCount=5000,
        confidence=0.999,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    nb_inliers = 0 if inliers is None else len(inliers)
else:
    ok, nb_inliers = False, 0
print(f"Correspondances validées (inliers) : {nb_inliers}")

if not ok or nb_inliers < MIN_INLIERS:
    print("\n=> PAS DANS LA BONNE PIÈCE (ou photo inexploitable)")
else:
    R, _ = cv2.Rodrigues(rvec)
    centre = (-R.T @ tvec).ravel()  # position du téléphone (repère COLMAP)
    regard = R.T @ np.array([0.0, 0.0, 1.0])  # direction du regard (repère COLMAP)

    # Vérification avec les murs et le sol de entites.json
    scene = json.load(open(SCENE, encoding="utf-8"))
    haut = np.array(scene["verticale"])
    entites = {e["id"]: e for e in scene["entites"]}
    sol = entites["FLOOR_001"]
    h_sol = sol["position"] * np.sign(np.dot(sol["normale"], haut))
    hauteur = float(centre @ haut - h_sol)
    print("\n=> BONNE PIÈCE")
    print(f"Position (COLMAP)  : {np.round(centre, 3)}")
    print(f"Regard   (COLMAP)  : {np.round(regard, 3)}")
    print(
        f"Hauteur au-dessus du sol : {hauteur:.2f} unités "
        f"(~{hauteur / 2.5:.2f} m avec 2,5 unités/m)"
    )
    dedans = True
    for e in scene["entites"]:
        if e["id"].startswith("WALL_"):
            d = float(np.dot(e["normale"], centre) - e["position"])
            dedans &= d > 0
            print(f"  distance à {e['id']} : {d:.2f}")
    print("Position à l'intérieur des 4 murs :", "OUI" if dedans else "NON (suspect)")

    resultat.update(
        {
            "bonne_piece": True,
            "inliers": nb_inliers,
            # Repère de la page web (modèle retourné : x, -y, -z)
            "position_web": [float(centre[0]), float(-centre[1]), float(-centre[2])],
            "regard_web": [float(regard[0]), float(-regard[1]), float(-regard[2])],
        }
    )

json.dump(resultat, open(SORTIE, "w", encoding="utf-8"), indent=2)
print(f"\nRésultat écrit dans {SORTIE}")
