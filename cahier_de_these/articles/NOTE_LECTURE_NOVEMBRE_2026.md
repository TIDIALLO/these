# Note de lecture : travaux récents (mai – novembre 2026)

> Complète [NOTE_LECTURE_6_TRAVAUX_2026.md](NOTE_LECTURE_6_TRAVAUX_2026.md). Ne reprend pas les travaux déjà fichés
> (2026/253, 2026/178, 2026/139, 2026/1164 = arXiv 2608.05736, 2026/2097, 2026/2061).
> Tout ce qui suit vient des **résumés** ePrint, lus le 14 novembre 2026. Les PDF n'ont pas encore été lus :
> chaque point marqué « ? » est à vérifier dans le texte complet.

## 1. À lire en priorité : ils touchent directement l'Article 1

### 1.1 Ma, Chen, Zhang, Yu, Wang — ePrint 2026/1066 (Tsinghua / Shandong, mai 2026)
**« Breaking Slope and Structure Restrictions: Broadening Hard-Label Cryptanalytic Extraction of PReLU Neural Networks »**

- **Problématique.** Les attaques hard-label sur PReLU existantes supposent une pente négative α < 1 et des réseaux contractants. Elles ne s'appliquent pas aux réseaux PReLU *expansifs*.
- **Méthode.** Une isomorphie de réseau « flip-and-scaling » lève la restriction sur α. Les auteurs identifient et comptent exactement les contraintes linéaires sur les états internes des réseaux expansifs, puis récupèrent les signatures des neurones.
- **Résultats.** Vérifié sur « plusieurs centaines » de réseaux PReLU expansifs. Pas de chiffres dans le résumé.
- **Cadre.** Hard-label, PReLU uniquement. Architecture connue : ?
- **Pour moi.** Avec Qi et al. (2026/178), le hard-label PReLU est maintenant **largement couvert**, y compris pour α ≥ 1 et pour les réseaux expansifs. Le résultat B sur PReLU n'est plus une contribution en soi.

### 1.2 Zhang, Zhang, Lu, Ren — ePrint 2026/848 (Zhejiang, révisé sept. 2026)
**« Cryptanalytic Extraction of Neural Networks for Privacy-Preserving Machine Learning »**

- **Problématique.** Les attaques connues se limitent aux réseaux contractants et reposent sur la non-dérivabilité de ReLU. L'extension aux activations lisses d'Asselineau et al. (2026/253, citée comme CRYPTO'26) demande une haute précision.
- **Idée clé.** En apprentissage préservant la confidentialité (PPML), les calculs se font en virgule fixe sur un anneau fini. Le débordement modulaire silencieux crée des **discontinuités observables, même pour une activation lisse**. Ces discontinuités jouent le rôle des coudes de ReLU.
- **Résultats.** Tous les paramètres sont extraits pour des réseaux expansifs à activations lisses non bornées. 8 réseaux CIFAR-10 et 8 réseaux expansifs. Récupération du signe à 100 %, avec 30 à 74 % de requêtes de moins que Neuron Wiggle.
- **Cadre.** Spécifique au PPML (virgule fixe). Hard-label ou sortie brute : ? (le résumé ne le dit pas).
- **Pour moi.** C'est le travail le plus proche d'une extraction « lisse ». Mais il **contourne** le problème en exploitant l'arithmétique modulaire. Le cas lisse en virgule flottante standard et en hard-label (ELU, GELU, SiLU) **semble encore ouvert**. À confirmer en lisant 2026/253 et 2026/848 en entier.

### 1.3 Li, Zhuang, Li, Tang, Duan, Gong — ePrint 2026/2722 (2 nov. 2026, très récent)
**« Normal-Jet Masking: A Retraining-Free Defense Against Cryptanalytic Extraction of Neural Networks »**

- **Problématique.** La seule défense connue, *Train to Defend* (Kurian & Aysu, NeurIPS 2025, fiche 13), impose de réentraîner le modèle. Elle ne protège donc pas un modèle déjà entraîné.
- **Méthode.** Un « emballage » ajouté après l'entraînement, qui laisse le modèle source intact. Il calibre un tube tangent-normal autour des données protégées. Des canaux de masquage privés restent inactifs dans le tube et injectent des activations linéaires par morceaux en dehors. La défense vise l'étape commune à toutes les attaques : **l'acquisition d'indices**.
- **Résultats.** Sur 7 MLP, le F1 des indices tirés des logits bruts chute de 53,8 à 93,1 %, et le coût en requêtes est multiplié par 1,4 à 9,3. Les points duaux purement hard-label sont **éliminés**. Sur CNN, l'accord reste ≥ 0,9993.
- **Cadre.** Évalué sur des réseaux **linéaires par morceaux** (ReLU), en soft-label et en hard-label. Preprint non relu par des pairs.
- **Pour moi.** Directement lié au volet « défenses » de la thèse et à l'idée B6. **Question ouverte naturelle : NJM tient-il sur Leaky ReLU, PReLU ou des activations lisses ?**

## 2. À connaître : état de l'art général

| ePrint | Titre (abrégé) | Problématique | Cadre |
|---|---|---|---|
| 2026/2095 (sept.) | *Extraction … Without Known Architecture Assumption* (Shen, Chen, Wang, Yu, Wang) | Toutes les attaques supposent l'architecture connue. Ici, profondeur, largeurs et poids sont devinés puis déterminés ensemble. | ReLU, réseaux entièrement connectés |
| 2026/1678 (août) | *Extraction of Multi-Head Softmax Attention Models* (Wang, Lei, Wei, Liu, Hu, Wang) | Le softmax est lisse et dépend de la séquence, donc les méthodes par morceaux ne s'appliquent pas. Première extraction équivalente d'une attention multi-tête, avec une précision de 2⁻⁵¹. | Sortie brute ? ; dimension 8, 6 têtes |
| 2026/902 (mai) | *End-to-End … Extraction of CNNs in the Hard-Label Setting* (Li, Gong, et al.) | CNN en hard-label : poids partagés, ambiguïté de signe par canal. Fidélité de 100 % sur MNIST et CIFAR-10. | Hard-label, ReLU + average pooling, architecture connue |
| 2026/719 (avr.) | *… Extraction of Graph Neural Networks in the Hard-Label Setting* (Li et al.) | Première extraction hard-label de GNN. Fidélité de 100 % sur ogbn-arxiv, avec 48,7 M de requêtes. | Hard-label, ReLU |
| 2026/168 (révisé sept.) | *Beyond Feedforward Networks: Cryptanalytic Extraction of RNNs* (Wei, Lei, Qi, et al.) | Les RNN réutilisent leurs paramètres à chaque pas de temps. Les auteurs construisent des réseaux feedforward équivalents. Jusqu'à 3 couches récurrentes. | Hard-label et sortie brute, ReLU |

**Retirés par leurs auteurs, à ne pas citer :** 2026/1025 (*Geometric Critical Point Screening*, retiré le 19/09) et 2026/2127 (*Limited Architecture Knowledge Setting*, retiré le 01/10).

## 3. Ce qui ressort

1. **Le hard-label sur activations linéaires par morceaux non-ReLU (PReLU, Leaky) est maintenant traité** par 2026/178 et 2026/1066. Le résultat B tel qu'il est ne sera pas nouveau.
2. **Le cas lisse (GELU, SiLU, ELU) reste le front.** 2026/253 le traite avec une haute précision, sans doute en sortie brute (?). 2026/848 le traite seulement en PPML. 1678 traite le softmax. Hard-label + lisse + virgule flottante : **pas trouvé de travail qui le couvre**. C'est la piste la plus prometteuse pour recentrer la contribution 1, sous réserve de vérification.
3. **Les « points duaux »** reviennent partout (2026/848, 902, 719, et NJM qui les élimine). Ce sont les intersections entre la frontière de décision et la frontière critique d'un neurone. C'est la brique de base du hard-label actuel, à maîtriser.
4. **Les défenses sont encore peu nombreuses** : Train to Defend (2025), puis NJM (novembre 2026). Les deux sont évaluées sur ReLU. Évaluer ces défenses au-delà de ReLU est un angle naturel pour le volet défense.
5. **Résultat A (couche de sortie).** 2026/719 mentionne que les « échelles diagonales s'annulent à la couche de sortie ». À regarder pour situer le résultat A.

## 4. Ordre de lecture proposé

1. 2026/1066 (PReLU hard-label) : savoir exactement ce qui reste du résultat B.
2. 2026/848 (lisse, PPML) et relecture de 2026/253 : vérifier si hard-label + lisse est vraiment ouvert.
3. 2026/2722 (NJM) : pour le volet défense et l'idée B6.
4. 2026/2095 et 2026/1678 : culture de l'état de l'art.
5. 2026/902, 719, 168 : en survol (extensions à d'autres architectures, toutes en ReLU).

## Sources
- https://eprint.iacr.org/2026/1066
- https://eprint.iacr.org/2026/848
- https://eprint.iacr.org/2026/2722
- https://eprint.iacr.org/2026/2095
- https://eprint.iacr.org/2026/1678
- https://eprint.iacr.org/2026/902
- https://eprint.iacr.org/2026/719
- https://eprint.iacr.org/2026/168
- https://eprint.iacr.org/2026/1025 (retiré)
- https://eprint.iacr.org/2026/2127 (retiré)
