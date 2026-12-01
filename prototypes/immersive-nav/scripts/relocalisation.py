"""
Module de relocalisation : charge la carte une fois, puis localise des photos.
Utilisé par serveur.py.
"""

import json

import cv2
import numpy as np

# Angles de vue essayés (degrés, sur le grand côté de l'image) : on garde le meilleur
CHAMPS_ESSAYES = (35, 45, 55, 65, 75)


class Localisateur:
    def __init__(self, carte, scene, min_inliers=30, ratio=0.8, taille_max=1600):
        self.min_inliers = min_inliers
        self.ratio = ratio
        self.taille_max = taille_max

        # Carte : empreintes SIFT + numéro du point 3D + positions 3D
        c = np.load(carte)
        self.point = c["point"]
        self.positions = c["positions"].astype(np.float64)
        desc = c["descripteurs"].astype(np.float32)

        # Index FLANN construit UNE fois (c'est l'étape la plus longue)
        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        self.flann.add([desc])
        self.flann.train()
        self.sift = cv2.SIFT_create(nfeatures=8000)

        # Sol et murs, pour vérifier que la position trouvée est plausible
        s = json.load(open(scene, encoding="utf-8"))
        self.haut = np.array(s["verticale"])
        entites = {e["id"]: e for e in s["entites"]}
        sol = entites["FLOOR_001"]
        self.h_sol = sol["position"] * np.sign(np.dot(sol["normale"], self.haut))
        self.murs = [
            (e["id"], np.array(e["normale"]), e["position"])
            for e in s["entites"]
            if e["id"].startswith("WALL_")
        ]

    def localiser(self, image_gris):
        """Renvoie un dictionnaire : bonne_piece, message, position_web, regard_web..."""
        # 1. Réduire la photo
        h, w = image_gris.shape
        e = min(1.0, self.taille_max / max(w, h))
        img = cv2.resize(
            image_gris, (round(w * e), round(h * e)), interpolation=cv2.INTER_AREA
        )
        h, w = img.shape

        # 2. SIFT au format COLMAP (RootSIFT x 512)
        kp, desc = self.sift.detectAndCompute(img, None)
        if desc is None or len(desc) < 10:
            return {
                "bonne_piece": False,
                "inliers": 0,
                "message": "Image trop sombre ou trop floue",
            }
        desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-7))
        desc = np.minimum(255, np.round(512 * desc)).astype(np.float32)

        # 3. Correspondances avec la carte (faites une seule fois)
        pts2d, pts3d = [], []
        for paire in self.flann.knnMatch(desc, k=2):
            if len(paire) < 2:
                continue
            m, n = paire
            meme_point = self.point[m.trainIdx] == self.point[n.trainIdx]
            if m.distance < self.ratio * n.distance or meme_point:
                pts2d.append(kp[m.queryIdx].pt)
                pts3d.append(self.positions[self.point[m.trainIdx]])
        if len(pts2d) < 6:
            return {
                "bonne_piece": False,
                "inliers": 0,
                "candidats": len(pts2d),
                "message": "Vous n'êtes pas dans la bonne pièce",
            }
        pts2d = np.array(pts2d)
        pts3d = np.array(pts3d)

        # 4. PnP + RANSAC pour plusieurs angles de vue : on garde celui qui
        #    explique le plus de correspondances (l'angle réel de la caméra est inconnu)
        meilleur = (0, None, None, None)  # (inliers, champ, rvec, tvec)
        for champ in CHAMPS_ESSAYES:
            f = (max(w, h) / 2) / np.tan(np.radians(champ / 2))
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts3d,
                pts2d,
                K,
                None,
                reprojectionError=8.0,
                iterationsCount=3000,
                confidence=0.999,
                flags=cv2.SOLVEPNP_SQPNP,
            )
            nb = 0 if (not ok or inliers is None) else len(inliers)
            if nb > meilleur[0]:
                meilleur = (nb, champ, rvec, tvec)
        nb_inliers, champ, rvec, tvec = meilleur

        if nb_inliers < self.min_inliers:
            return {
                "bonne_piece": False,
                "inliers": nb_inliers,
                "candidats": len(pts2d),
                "message": "Vous n'êtes pas dans la bonne pièce",
            }

        R, _ = cv2.Rodrigues(rvec)
        centre = (-R.T @ tvec).ravel()
        regard = R.T @ np.array([0.0, 0.0, 1.0])

        # 5. Vérifications : à l'intérieur des murs ? à quelle distance de chacun ?
        distances = {
            nom: round(float(np.dot(n, centre) - p), 2) for nom, n, p in self.murs
        }
        dedans = all(d > 0 for d in distances.values())
        hauteur = float(centre @ self.haut - self.h_sol)
        if not dedans:
            return {
                "bonne_piece": False,
                "inliers": nb_inliers,
                "champ": champ,
                "distances_murs": distances,
                "message": "Position incohérente (hors des murs) : réessayez",
            }

        return {
            "bonne_piece": True,
            "inliers": nb_inliers,
            "champ": champ,
            "message": "Pièce reconnue",
            "hauteur": round(hauteur, 2),
            "distances_murs": distances,
            # repère de la page web (modèle retourné : x, -y, -z)
            "position_web": [float(centre[0]), float(-centre[1]), float(-centre[2])],
            "regard_web": [float(regard[0]), float(-regard[1]), float(-regard[2])],
        }
