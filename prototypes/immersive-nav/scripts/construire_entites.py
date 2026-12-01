import json

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

DENSE = r"D:\projet4\colibrimo_dense\scene_dense.ply"
SORTIE_JSON = r"data\work\entites.json"
SORTIE_PLAN = r"data\work\plan_piece.png"
NB_PLANS_MAX, SEUIL_DISTANCE, MIN_POINTS = 12, 0.03, 5000
COS_PARALLELE = np.cos(np.radians(10))
ECART_MEME_PLAN = 0.25

o3d.utility.random.seed(42)  # RANSAC reproductible : mêmes résultats à chaque lancement

# ---------- 1. Détection des plans ----------
nuage = o3d.io.read_point_cloud(DENSE).voxel_down_sample(0.03)
reste, plans = nuage, []
for _ in range(NB_PLANS_MAX):
    modele, idx = reste.segment_plane(SEUIL_DISTANCE, 3, 2000)
    if len(idx) < MIN_POINTS:
        break
    n = np.array(modele[:3])
    n /= np.linalg.norm(n)
    plans.append({"n": n, "pts": np.asarray(reste.select_by_index(idx).points)})
    reste = reste.select_by_index(idx, invert=True)

# ---------- 2. Verticale et hauteur de la pièce ----------
sol = max(plans, key=lambda p: len(p["pts"]))
haut = sol["n"].copy()
tous = np.asarray(nuage.points)
if np.median((tous - sol["pts"].mean(0)) @ haut) < 0:
    haut = -haut
h_sol = np.median(sol["pts"] @ haut)
h_piece = np.percentile(tous @ haut, 98) - h_sol


def parallele(a, b):
    return abs(a @ b) > COS_PARALLELE


def position(g):
    return np.median(g["pts"] @ g["n"])


# ---------- 3. Fusion des plans parallèles et proches ----------
groupes = []
for p in plans:
    for g in groupes:
        if parallele(p["n"], g["n"]):
            if p["n"] @ g["n"] < 0:
                p["n"] = -p["n"]
            if abs(np.median(p["pts"] @ g["n"]) - position(g)) < ECART_MEME_PLAN:
                g["pts"] = np.vstack([g["pts"], p["pts"]])
                break
    else:
        groupes.append({"n": p["n"].copy(), "pts": p["pts"]})

horizontaux = [g for g in groupes if abs(g["n"] @ haut) > COS_PARALLELE]
verticaux = [g for g in groupes if abs(g["n"] @ haut) < 0.2]

# ---------- 4. Murs = les deux plans extrêmes de chaque direction ----------
familles = []
for g in verticaux:
    for f in familles:
        if parallele(g["n"], f[0]["n"]):
            if g["n"] @ f[0]["n"] < 0:
                g["n"] = -g["n"]
            f.append(g)
            break
    else:
        familles.append([g])

murs, surfaces = [], []
for f in familles:
    ref = f[0]["n"]  # normale de référence, lue AVANT le tri
    f.sort(key=lambda g: np.median(g["pts"] @ ref))
    if len(f) >= 2:
        murs += [f[0], f[-1]]
        surfaces += f[1:-1]
    else:
        murs += f

# Centre de la pièce et axes horizontaux
centre = np.mean([g["pts"].mean(0) for g in murs], axis=0)
e1 = murs[0]["n"] - (murs[0]["n"] @ haut) * haut
e1 /= np.linalg.norm(e1)
e2 = np.cross(haut, e1)

# Normales des murs tournées vers l'intérieur de la pièce
for g in murs:
    if (centre - g["pts"].mean(0)) @ g["n"] < 0:
        g["n"] = -g["n"]


# Numérotation stable : on tourne autour du centre de la pièce
def angle(g):
    c = g["pts"].mean(0) - centre
    return np.arctan2(c @ e2, c @ e1)


murs.sort(key=angle)
surfaces.sort(key=angle)


# ---------- 5. Construction des entités ----------
def decrire(ident, type_, g):
    pts, n = g["pts"], g["n"]
    h = pts @ haut - h_sol
    ent = {
        "id": ident,
        "type": type_,
        "nb_points": int(len(pts)),
        "normale": np.round(n, 4).tolist(),
        "position": round(float(np.median(pts @ n)), 4),
        "hauteur_min": round(float(np.percentile(h, 1)), 3),
        "hauteur_max": round(float(np.percentile(h, 99)), 3),
    }
    if type_ in ("WALL", "SURFACE"):
        t = np.cross(haut, n)
        ent["etendue"] = [
            round(float(np.percentile(pts @ t, 1)), 3),
            round(float(np.percentile(pts @ t, 99)), 3),
        ]
    return ent


entites = []
for i, g in enumerate(murs, 1):
    entites.append(decrire(f"WALL_{i:03d}", "WALL", g))
for i, g in enumerate(surfaces, 1):
    entites.append(decrire(f"SURFACE_{i:03d}", "SURFACE", g))
compteurs = {}
for g in sorted(horizontaux, key=lambda g: np.median(g["pts"] @ haut)):
    h = np.median(g["pts"] @ haut) - h_sol
    type_ = (
        "FLOOR"
        if abs(h) < 0.1 * h_piece
        else ("CEILING" if h > 0.8 * h_piece else "HORIZONTAL")
    )
    compteurs[type_] = compteurs.get(type_, 0) + 1
    entites.append(decrire(f"{type_}_{compteurs[type_]:03d}", type_, g))

scene = {
    "unite": "COLMAP (échelle arbitraire, non métrique)",
    "verticale": np.round(haut, 4).tolist(),
    "hauteur_piece": round(float(h_piece), 3),
    "entites": entites,
}
with open(SORTIE_JSON, "w", encoding="utf-8") as f:
    json.dump(scene, f, indent=2, ensure_ascii=False)

for e in entites:
    print(
        f"{e['id']:16s} {e['nb_points']:7d} points | hauteur {e['hauteur_min']:.2f} -> {e['hauteur_max']:.2f}"
    )
print("\nScène enregistrée dans", SORTIE_JSON)

# ---------- 6. Plan vu de dessus ----------
fig, ax = plt.subplots(figsize=(9, 9))
ax.scatter(tous @ e1, tous @ e2, s=0.1, c="lightgray")
for ident, g in [(e["id"], g) for e, g in zip(entites, murs + surfaces, strict=False)]:
    x, y = g["pts"] @ e1, g["pts"] @ e2
    style = "o" if ident.startswith("WALL") else "x"
    ax.scatter(x, y, s=0.5, marker=style)
    ax.annotate(ident, (np.median(x), np.median(y)), fontsize=10, weight="bold")
ax.set_aspect("equal")
ax.set_title("Plan de la pièce - entités Colibrimo")
plt.savefig(SORTIE_PLAN, dpi=120)
plt.show()
