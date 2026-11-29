"""
TP ReLU avec PyTorch : la fonction, ses cas pratiques, et un vrai reseau entraine.

Lance (depuis ce dossier, pas depuis la racine du depot, a cause du dossier
code/ qui masque un module standard de Python) :
    python tp_relu_pytorch.py
Produit : tp_relu_pytorch.png
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)
x = torch.linspace(-3, 3, 601)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# 1. ReLU et sa derivee
ax = axes[0, 0]
ax.plot(x, torch.relu(x), lw=2.5, label="ReLU(z) = max(0, z)")
ax.plot(x, (x > 0).float(), "--", lw=2, label="derivee : 0 si z<0, 1 si z>0")
ax.axvline(0, color="red", ls=":", lw=1)
ax.annotate("coude en z = 0", (0, 0), (0.6, 1.8), arrowprops=dict(arrowstyle="->", color="red"), color="red")
ax.set_title("1. ReLU et sa derivee")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# 2. Un neurone : ReLU(w x + b), le coude se place en x = -b/w
ax = axes[0, 1]
for w, b in [(1, 0), (1, -1), (2, -1), (-1, 1)]:
    ax.plot(x, torch.relu(w * x + b), lw=2, label=f"w={w}, b={b} : coude en x={-b / w:g}")
ax.set_title("2. Un neurone ReLU(w x + b)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# 3. Deux neurones combines : |x - 1|
ax = axes[0, 2]
h1 = torch.relu(x - 1)
h2 = torch.relu(-x + 1)
ax.plot(x, h1, "--", label="h1 = ReLU(x - 1)")
ax.plot(x, h2, "--", label="h2 = ReLU(-x + 1)")
ax.plot(x, h1 + h2, lw=2.5, color="black", label="y = h1 + h2 = |x - 1|")
ax.set_title("3. Deux neurones : un V impossible avec une droite")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# 4. Cas pratique "seuil" : salaire au-dela d'un plafond d'exoneration
ax = axes[1, 0]
revenu = torch.linspace(0, 100, 201)
impot = 0.2 * torch.relu(revenu - 30)
ax.plot(revenu, impot, lw=2.5, color="purple")
ax.axvline(30, color="red", ls=":")
ax.set_xlabel("revenu (k)"); ax.set_ylabel("impot (k)")
ax.set_title("4. Cas concret : impot = 20% x ReLU(revenu - 30)")
ax.grid(alpha=0.3)

# 5. Un vrai reseau PyTorch entraine sur y = x^2
cible = x ** 2
reseau = nn.Sequential(nn.Linear(1, 6), nn.ReLU(), nn.Linear(6, 1))
optim = torch.optim.Adam(reseau.parameters(), lr=0.03)
X = x.unsqueeze(1)
for etape in range(3000):
    perte = ((reseau(X).squeeze() - cible) ** 2).mean()
    optim.zero_grad(); perte.backward(); optim.step()

with torch.no_grad():
    pred = reseau(X).squeeze()
    w1 = reseau[0].weight.squeeze()
    b1 = reseau[0].bias
    coudes = (-b1 / w1).numpy()

ax = axes[1, 1]
ax.plot(x, cible, lw=4, alpha=0.3, label="cible y = x^2")
ax.plot(x, pred, lw=2, color="black", label=f"reseau 6 neurones ReLU (perte {perte.item():.3f})")
for c in coudes:
    if -3 <= c <= 3:
        ax.axvline(c, color="red", ls=":", lw=1)
ax.set_title("5. Reseau entraine : une courbe faite de segments")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# 6. Neurone mort : si w x + b < 0 partout, sortie et gradient nuls
ax = axes[1, 2]
vivant = torch.relu(0.8 * x + 0.5)
mort = torch.relu(0.1 * x - 5)
ax.plot(x, vivant, lw=2, label="neurone vivant : ReLU(0.8x + 0.5)")
ax.plot(x, mort, lw=2, label="neurone mort : ReLU(0.1x - 5) = 0 partout")
ax.set_title("6. Neurone mort : ne sort jamais rien, n'apprend plus")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("tp_relu_pytorch.png", dpi=110)

print(f"Perte finale du reseau : {perte.item():.4f}")
print("Coudes appris (x = -b/w) :", sorted(round(float(c), 3) for c in coudes))
print("Exemple : ReLU([-2, -0.5, 0, 1, 3]) =", torch.relu(torch.tensor([-2., -0.5, 0., 1., 3.])).tolist())
