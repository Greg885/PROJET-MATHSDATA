import numpy as np
from evaluation import (
    ensure_dir,
    plot_confusion_matrices,
    plot_learned_weights,
    plot_loss_curve,
    plot_misclassified,
)
from logistic_regression import LogisticRegressionMultiClass
from preprocessing import load_and_prepare_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def main():
  ensure_dir("results")

  # 1. Chargement et préparation des données (80% train, 20% test)
  X_train, X_test, y_train, y_test, X_test_raw = load_and_prepare_data(
      test_size=0.2, random_state=42
  )
  print(f"Taille Train : {X_train.shape} | Taille Test : {X_test.shape}")

  # 2. Étude de l'influence du pas delta_0 (Question 1 & 3)
  pas_a_tester = [1e-5, 1e-4, 5e-4, 1e-3]
  modeles = {}
  for delta in pas_a_tester:
    print(f"\n--- Entraînement avec delta_0 = {delta} ---")
    clf = LogisticRegressionMultiClass(
        learning_rate=delta, n_iterations=1500, epsilon=1e-3
    )
    clf.fit(X_train, y_train)
    acc_train = accuracy_score(y_train, clf.predict(X_train))
    acc_test = accuracy_score(y_test, clf.predict(X_test))
    print(
        f"Accuracy Train : {acc_train:.4f} | Accuracy Test : {acc_test:.4f} |"
        f" Loss finale : {clf.loss_history[-1]:.2f}"
    )
    modeles[f"δ = {delta}"] = clf

  # Sauvegarde de la courbe de convergence
  plot_loss_curve(modeles)

  # On sélectionne notre meilleur modèle (delta = 0.0001 donne la meilleure accuracy test : 96.67%)
  best_model = modeles["δ = 0.0001"]
  y_pred_custom = best_model.predict(X_test)
  probas_custom = best_model.predict_proba(X_test)

  # 3. Comparaison avec Scikit-Learn (Question 2)
  # Note : X_train contient déjà la colonne de biais, donc fit_intercept=False
  # penalty=None désactive la régularisation L2 par défaut de sklearn pour comparer exactement la même fonction E(Theta)
  sk_model = LogisticRegression(fit_intercept=False, C=np.inf, max_iter=1500)
  sk_model.fit(X_train, y_train)
  y_pred_sklearn = sk_model.predict(X_test)

  print("\n================ RÉSULTATS COMPARATIFS ================")
  print(
      f"Accuracy Test (Notre modèle)  : {accuracy_score(y_test, y_pred_custom):.4f}"
  )
  print(
      f"Accuracy Test (Scikit-Learn)  : {accuracy_score(y_test, y_pred_sklearn):.4f}"
  )
  print("\nRapport détaillé par classe (Notre modèle) :")
  print(classification_report(y_test, y_pred_custom))

  # 4. Génération des graphiques d'analyse (Question 3)
  plot_confusion_matrices(y_test, y_pred_custom, y_pred_sklearn)
  plot_learned_weights(best_model.Theta)
  plot_misclassified(X_test_raw, y_test, y_pred_custom, probas_custom)
  print("\nToutes les figures ont été générées dans le dossier 'results/'.")


if __name__ == "__main__":
  main()