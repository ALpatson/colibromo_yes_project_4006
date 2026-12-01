"""
Serveur Colibrimo (remplace python -m http.server) :
- envoie la page web et ses fichiers (dossier web/)
- POST /api/localiser : reçoit une photo, renvoie la position dans la pièce
- HTTPS si data/work/certificat/ existe (créé par creer_certificat.py)
Lancer depuis colibrimo-renovation : python scripts/serveur.py
"""

import os
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from relocalisation import Localisateur

DOSSIER_WEB = os.path.abspath("web")
DOSSIER_PHOTOS = os.path.abspath(r"data\work\photos_recues")  # pour vérifier après coup
CERTIFICAT = os.path.abspath(r"data\work\certificat\cert.pem")
CLE = os.path.abspath(r"data\work\certificat\cle.pem")
os.makedirs(DOSSIER_PHOTOS, exist_ok=True)

print("Chargement de la carte de relocalisation...")
debut = time.time()
localisateur = Localisateur(
    r"data\work\carte_relocalisation.npz", r"data\work\entites.json"
)
print(f"Carte prête en {time.time() - debut:.0f} s")

app = Flask(__name__, static_folder=None)


@app.route("/")
def accueil():
    return send_from_directory(DOSSIER_WEB, "index.html")


@app.route("/<path:fichier>")
def fichiers(fichier):
    return send_from_directory(DOSSIER_WEB, fichier)


@app.route("/api/localiser", methods=["POST"])
def localiser():
    photo = request.files.get("photo")
    if photo is None:
        return jsonify({"erreur": "aucune photo reçue (champ 'photo')"}), 400

    octets = photo.read()
    image = cv2.imdecode(np.frombuffer(octets, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return jsonify({"erreur": "image illisible"}), 400

    # On garde la photo reçue : utile pour comprendre une mauvaise localisation
    nom = time.strftime("%Y%m%d_%H%M%S") + ".jpg"
    with open(os.path.join(DOSSIER_PHOTOS, nom), "wb") as f:
        f.write(octets)

    debut = time.time()
    r = localisateur.localiser(image)
    r["duree_s"] = round(time.time() - debut, 2)

    print(f"\n[{nom}] {r['message']} - inliers {r['inliers']} - {r['duree_s']} s")
    if "champ" in r:
        print(f"  angle de vue retenu : {r['champ']}°")
    if "distances_murs" in r:
        print(f"  distances aux murs  : {r['distances_murs']}")
    if r.get("bonne_piece"):
        print(
            f"  hauteur : {r['hauteur']} unités - position (web) : "
            f"{[round(v, 2) for v in r['position_web']]}"
        )
    return jsonify(r)


if __name__ == "__main__":
    if os.path.exists(CERTIFICAT) and os.path.exists(CLE):
        print(
            "HTTPS activé : ouvrez https://<adresse>:8000 (et acceptez l'avertissement)"
        )
        app.run(
            host="0.0.0.0", port=8000, threaded=False, ssl_context=(CERTIFICAT, CLE)
        )
    else:
        print(
            "Pas de certificat : HTTP (lancez scripts/creer_certificat.py pour le HTTPS)"
        )
        app.run(host="0.0.0.0", port=8000, threaded=False)
