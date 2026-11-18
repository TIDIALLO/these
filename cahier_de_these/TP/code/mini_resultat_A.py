"""
Resultat A en miniature : retrouver une couche de sortie a partir du seul argmax.

3 classes, y en dimension 2, et on prend y = x (H2 devient triviale).
  inconnues : 3 x (2 + 1) = 9
  degres de liberte : d + 2 = 4   (translation 3, echelle 1)
  rang maximal : 9 - 4 = 5
Tout le reste est identique au vrai script, en 50 lignes.

Lance :  python mini_resultat_A.py
"""
import numpy as np

rng = np.random.default_rng(0)
K, D = 3, 2                                   # classes, dimension de y
A, b = rng.normal(size=(K, D)), rng.normal(size=K)
oracle = lambda y: int(np.argmax(A @ y + b))  # l'attaquant ne voit que ceci


def point_de_transition():
    """Dichotomie entre deux points de classes differentes."""
    while True:
        lo, hi = rng.normal(0, 3, D), rng.normal(0, 3, D)
        if oracle(lo) != oracle(hi):
            break
    for _ in range(55):                       # au-dela, precision machine
        mid = (lo + hi) / 2
        if oracle(mid) == oracle(lo):
            lo = mid
        else:
            hi = mid
    return lo, hi


# 1. Une ligne par point : (A_i - A_j).y + (b_i - b_j) = 0
lignes = []
for _ in range(6 * 5):
    lo, hi = point_de_transition()
    i, j, y = oracle(lo), oracle(hi), (lo + hi) / 2
    ligne = np.zeros(K * (D + 1))
    ligne[i * (D + 1):(i + 1) * (D + 1)] = np.append(y, 1)
    ligne[j * (D + 1):(j + 1) * (D + 1)] = -np.append(y, 1)
    lignes.append(ligne)
M = np.array(lignes)
print("rang du systeme :", np.linalg.matrix_rank(M, tol=1e-8), "/ 5")

# 2. Fixer 4 variables : bloc de la classe 0 a zero, premier coeff de la classe 1 a 1
fixes = list(range(D + 1)) + [D + 1]
libres = [k for k in range(M.shape[1]) if k not in fixes]
theta = np.zeros(M.shape[1])
theta[D + 1] = 1.0
theta[libres] = np.linalg.lstsq(M[:, libres], -M[:, D + 1], rcond=None)[0]
A_hat, b_hat = theta.reshape(K, D + 1)[:, :D], theta.reshape(K, D + 1)[:, D]

# 3. Signe : une seule requete
y0 = rng.normal(size=D)
if np.argmax(A_hat @ y0 + b_hat) != oracle(y0):
    A_hat, b_hat = -A_hat, -b_hat
    print("signe inverse (c < 0), corrige en 1 requete")

# 4. Verification
test = rng.normal(0, 3, (5000, D))
accord = sum(np.argmax(A_hat @ y + b_hat) == oracle(y) for y in test)
print("accord :", accord, "/ 5000")
