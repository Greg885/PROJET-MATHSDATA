# Classification de chiffres manuscrits (`digits`) — Régression Logistique Multi-classes *from scratch*

Projet réalisé dans le cadre du cours **Mathématiques pour les data sciences** (ENSISA - 2A IR).  
Superviseur et Professeur : Joël Dion  
Elèves : Marius Keltz, Grégory Runser et Julien Koerber

---

## 1. Présentation du projet

L'objectif de ce projet est de concevoir et d'implémenter **from scratch** (en Python / NumPy pur) un classifieur d'images basé sur la **régression logistique multi-classes**, puis de comparer ses performances à l'implémentation de référence de `scikit-learn`.

* **Jeu de données :** `digits` de `scikit-learn` ($1797$ images en niveaux de gris de taille $8 \times 8$, soit $p = 64$ pixels par image, réparties en $C = 10$ classes de `0` à `9`).
* **Modèle mathématique (Chapitre 5) :**
  * Standardisation des entrées $x_{\text{norm}} = \frac{x - \bar{x}}{\sigma_x}$ et ajout d'une colonne de $1$ pour le biais $\theta_0$ ($X \in \mathcal{M}_{N, 65}(\mathbb{R})$).
  * Calcul des probabilités d'appartenance à chaque classe via la fonction $\text{softmax}_C$ :
    $$g_\Theta(x^i) = \text{softmax}_C(\Theta x^i) = \left( \frac{e^{{}^t\theta^c x^i}}{\sum_{j=1}^C e^{{}^t\theta^j x^i}} \right)_{1 \le c \le C}$$
  * Minimisation de la fonction d'erreur d'**entropie croisée** par **descente de gradient** (Chapitres 1 & 5) :
    $$\mathcal{E}(\Theta) = -\sum_{i=1}^N {}^t y^i \ln\left(g_\Theta(x^i)\right) \quad \text{et} \quad \nabla \mathcal{E}(\Theta) = \sum_{i=1}^N \left(g_\Theta(x^i) - y^i\right) {}^t x^i$$

---

## 2. Arborescence du dépôt

```text
projet-digit/
│
├── results/                        # Graphiques générés automatiquement pour le poster
│   ├── courbe_apprentissage.png    # Évolution de l'entropie croisée selon le pas δ_0
│   ├── matrices_confusion.png      # Comparaison Notre modèle vs Scikit-Learn
│   ├── poids_classes_theta.png     # Visualisation 8x8 des poids appris par classe
│   └── erreurs_classification.png  # Analyse visuelle des images mal classées
│
├── src/
│   ├── preprocessing.py            # Chargement, split train/test, standardisation, biais, one-hot
│   ├── logistic_regression.py      # Classe LogisticRegressionMultiClass (Softmax, CE, Gradient Descent)
│   ├── evaluation.py               # Calcul des métriques et génération des figures d'analyse
│   └── main.py                     # Script principal d'exécution et de comparaison
│
├── requirements.txt                # Liste des dépendances Python
└── README.md                       # Documentation du projet
```

---

## 3. Installation et lancement

### Prérequis
* Python 3.8 ou supérieur

### Étapes d'exécution

1. **Se placer à la racine du projet :**
   ```bash
   cd projet-digit
   ```

2. **Créer et activer un environnement virtuel (recommandé) :**
   ```bash
   python -m venv venv
   
   # Sous Windows :
   venv\Scripts\activate
   
   # Sous Linux / macOS :
   source venv/bin/activate
   ```

3. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt
   ```

4. **Lancer le projet :**
   ```bash
   python src/main.py
   ```
   *Les métriques comparatives s'affichent dans le terminal et les 4 graphiques d'analyse sont enregistrés dans le dossier `results/`.*

---

## 4. Répartition du travail (Qui a codé quoi ?)

Le développement a été structuré en 3 modules indépendants répartis entre les membres du groupe :

| Membre | Fichier(s) Python | Fonctions / Classes codées | Ce que fait précisément son code |
| :--- | :--- | :--- | :--- |
| **Marius Keltz** | `src/preprocessing.py` | `load_and_prepare_data()`<br>`to_one_hot()` | • Charge le dataset `digits` ($1797 \times 64$)<br>• Découpe en Train ($80\%$) et Test ($20\%$) avec `train_test_split` stratifié<br>• Calcule la moyenne $\bar{x}$ et l'écart-type $\sigma_x$ sur le Train et standardise les données (en gérant $\sigma_x = 0$)<br>• Ajoute la colonne de $1$ pour le biais $\theta_0$<br>• Encode les labels $y$ en matrice One-Hot $Y$ ($N \times 10$) |
| **Grégory Runser** | `src/logistic_regression.py` | Classe `LogisticRegressionMultiClass` :<br>• `softmax()`<br>• `compute_loss()`<br>• `fit()`<br>• `predict_proba()`<br>• `predict()` | • Implémente la fonction $\text{softmax}_C$ stabilisée numériquement<br>• Calcule l'entropie croisée $\mathcal{E}(\Theta)$<br>• Exécute la boucle de descente de gradient avec calcul matriciel du gradient $\nabla \mathcal{E}(\Theta) = {}^t(G - Y)X$, test d'arrêt $\|\nabla \mathcal{E}\| \le \epsilon$, pas décroissant et moment $\mu$<br>• Prédit les probabilités et la classe finale via $\arg\max$ |
| **Julien Koerber** | `src/evaluation.py`<br>`src/main.py` | `plot_loss_curve()`<br>`plot_confusion_matrices()`<br>`plot_learned_weights()`<br>`plot_misclassified()`<br>`main()` | • Orchestre l'entraînement pour plusieurs valeurs de $\delta_0$ ($10^{-5}$ à $10^{-3}$)<br>• Configure et entraîne le modèle de référence `LogisticRegression` de `scikit-learn` (`C=np.inf`)<br>• Calcule les scores (`accuracy_score`, `classification_report`)<br>• Génère les 4 figures PNG dans `results/` (courbe de loss, matrices de confusion, gabarits $8 \times 8$ des poids $\Theta$ et erreurs de classification) |

---

## 5. Principaux résultats obtenus

* **Meilleure généralisation :** Avec un pas $\delta_0 = 10^{-4}$ sur $1500$ itérations, notre modèle atteint **96,67 % d'accuracy** sur le jeu de test (contre **99,58 %** sur le jeu d'entraînement), égalant les performances de `scikit-learn` sans régularisation.
* **Influence du pas d'apprentissage :** Un pas trop faible ($10^{-5}$) ralentit la convergence ($94,44\%$ en test), tandis qu'un pas trop élevé ($\ge 5 \cdot 10^{-4}$) mène à $100\%$ d'accuracy sur le train mais fait légèrement baisser le score en test ($96,11\%$), illustrant le phénomène de surapprentissage.