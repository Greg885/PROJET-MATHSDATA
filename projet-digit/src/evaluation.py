import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix


def ensure_dir(directory="results"):
  if not os.path.exists(directory):
    os.makedirs(directory)


def plot_loss_curve(models_dict, save_path="results/courbe_apprentissage.png"):
  plt.figure(figsize=(8, 5))
  for label, model in models_dict.items():
    plt.plot(model.loss_history, label=label, linewidth=2)
  plt.xlabel("Itération k")
  plt.ylabel("Entropie croisée E(Θ)")
  plt.title("Convergence de la descente de gradient (Entropie croisée)")
  plt.yscale("log")
  plt.grid(True, linestyle="--", alpha=0.6)
  plt.legend()
  plt.tight_layout()
  plt.savefig(save_path, dpi=300)
  plt.close()


def plot_confusion_matrices(
    y_test, y_pred_custom, y_pred_sklearn, save_dir="results"
):
  fig, axes = plt.subplots(1, 2, figsize=(12, 5))

  cm_custom = confusion_matrix(y_test, y_pred_custom)
  disp1 = ConfusionMatrixDisplay(
      confusion_matrix=cm_custom, display_labels=range(10)
  )
  disp1.plot(ax=axes[0], cmap="Blues", colorbar=False)
  axes[0].set_title(
      f"Notre modèle (Acc: {accuracy_score(y_test, y_pred_custom):.2%})"
  )

  cm_sk = confusion_matrix(y_test, y_pred_sklearn)
  disp2 = ConfusionMatrixDisplay(
      confusion_matrix=cm_sk, display_labels=range(10)
  )
  disp2.plot(ax=axes[1], cmap="Greens", colorbar=False)
  axes[1].set_title(
      f"Scikit-Learn (Acc: {accuracy_score(y_test, y_pred_sklearn):.2%})"
  )

  plt.tight_layout()
  plt.savefig(f"{save_dir}/matrices_confusion.png", dpi=300)
  plt.close()


def plot_learned_weights(Theta, save_path="results/poids_classes_theta.png"):
  """Visualise les coefficients (theta_1^c, ..., theta_64^c) sous forme d'images 8x8."""
  # 1. constrained_layout=True gère automatiquement l'espace avec la colorbar et le suptitle
  # 2. figsize élargi (14, 5.5) pour donner de l'air entre les 5 colonnes
  fig, axes = plt.subplots(2, 5, figsize=(14, 5.5), constrained_layout=True)

  weights_pixels = Theta[:, 1:]
  vmax = np.max(np.abs(weights_pixels))

  for c, ax in enumerate(axes.flat):
    img_weights = weights_pixels[c].reshape(8, 8)
    im = ax.imshow(img_weights, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    # 3. Police légèrement réduite (fontsize=10) pour éviter que les titres voisins se touchent
    ax.set_title(f"Classe {c} (biais={Theta[c, 0]:.2f})", fontsize=10, pad=6)
    ax.axis("off")

  fig.colorbar(
      im,
      ax=axes.ravel().tolist(),
      shrink=0.8,
      pad=0.02,  # Ajoute une petite marge entre les graphiques et la barre
      label="Valeur du coefficient θ_j^c",
  )

  fig.suptitle(
      "Interprétation des poids appris par classe (Rouge = positif, Bleu ="
      " négatif)",
      fontsize=13,
  )

  # bbox_inches="tight" garantit qu'aucun texte n'est coupé sur les bords lors de l'export
  plt.savefig(save_path, dpi=300, bbox_inches="tight")
  plt.close()


def plot_misclassified(
    X_test_raw,
    y_test,
    y_pred,
    probas,
    save_path="results/erreurs_classification.png",
):
  """Affiche jusqu'à 10 images mal classées avec leur probabilité prédite."""
  errors_idx = np.where(y_test != y_pred)[0]
  n_show = min(10, len(errors_idx))

  fig, axes = plt.subplots(2, 5, figsize=(12, 5))
  for idx_plot, ax in enumerate(axes.flat):
    if idx_plot < n_show:
      i = errors_idx[idx_plot]
      ax.imshow(X_test_raw[i].reshape(8, 8), cmap="gray_r")
      pred_c = y_pred[i]
      true_c = y_test[i]
      conf = probas[i, pred_c]
      ax.set_title(f"Vrai: {true_c} | Préd: {pred_c}\n(p={conf:.2f})", fontsize=9)
    ax.axis("off")

  plt.suptitle(
      f"Exemples d'erreurs de classification ({len(errors_idx)} erreurs sur"
      f" {len(y_test)})",
      fontsize=12,
  )
  plt.tight_layout()
  plt.savefig(save_path, dpi=300)
  plt.close()