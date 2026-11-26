import numpy as np
from preprocessing import to_one_hot


class LogisticRegressionMultiClass:

  def __init__(
      self,
      learning_rate=0.01,
      n_iterations=1000,
      epsilon=1e-4,
      decay=None,
      momentum=0.0,
  ):
    """Paramètres basés sur le Chapitre 1 (Section 2) :

    - learning_rate : pas initial delta_0
    - n_iterations : nombre maximum d'itérations
    - epsilon : seuil d'arrêt sur la norme du gradient ||grad E(Theta)|| >
    epsilon
    - decay : 'linear' pour delta_k = delta_0 / (k + 1), ou None (pas fixe)
    - momentum : mu dans [0, 1] (Définition 2.3, Chapitre 1)
    """
    self.delta_0 = learning_rate
    self.n_iterations = n_iterations
    self.epsilon = epsilon
    self.decay = decay
    self.mu = momentum
    self.Theta = None
    self.loss_history = []
    self.grad_norm_history = []

  @staticmethod
  def softmax(Z):
    """Définition 2.4 (Chapitre 5) appliquée ligne par ligne sur Z de taille (N, C)."""
    # Décalage par le max de chaque ligne pour la stabilité numérique (mathématiquement invariant)
    Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

  def compute_loss(self, G, Y_one_hot):
    """Définition 4.3 (Chapitre 5) : Entropie croisée E(Theta) = - sum_{i,c} y_i^c ln(g_Theta(x^i)_c)."""
    # Clipping léger pour éviter ln(0)
    G_clipped = np.clip(G, 1e-15, 1.0)
    return -np.sum(Y_one_hot * np.log(G_clipped))

  def fit(self, X, y, num_classes=10):
    """Algorithme de descente de gradient (Chapitre 1, Définition 2.1 & 2.3)."""
    N, d = X.shape  # d = p + 1 (65 ici)
    Y_one_hot = to_one_hot(y, num_classes)

    # Initialisation de Theta dans M_{C, p+1}(R) à zéro
    self.Theta = np.zeros((num_classes, d))
    Theta_prev = np.copy(self.Theta)

    self.loss_history = []
    self.grad_norm_history = []

    for k in range(self.n_iterations):
      # 1. Passe avant : Z = X @ Theta^T -> (N, C), puis G = softmax(Z)
      Z = X @ self.Theta.T
      G = self.softmax(Z)

      # 2. Calcul de l'erreur E(Theta_k)
      loss = self.compute_loss(G, Y_one_hot)
      self.loss_history.append(loss)

      # 3. Calcul du gradient (Chapitre 5, Proposition 4.2) :
      # grad E(Theta) = sum_i (g(x^i) - y^i) (x^i)^T = (G - Y)^T @ X
      grad = (G - Y_one_hot).T @ X

      # Vérification du critère d'arrêt : ||grad E(Theta_k)|| <= epsilon
      grad_norm = np.linalg.norm(grad)
      self.grad_norm_history.append(grad_norm)
      if grad_norm <= self.epsilon:
        print(f"Convergence atteinte à l'itération {k} (||grad|| = {grad_norm:.6f})")
        break

      # 4. Choix du pas delta_k (Chapitre 1, Remarque 2.1)
      if self.decay == "linear":
        delta_k = self.delta_0 / (k + 1)
      else:
        delta_k = self.delta_0

      # 5. Mise à jour des paramètres (avec ou sans moment, Définition 2.3)
      velocity = self.Theta - Theta_prev
      Theta_prev = np.copy(self.Theta)
      self.Theta = self.Theta + self.mu * velocity - delta_k * grad

    return self

  def predict_proba(self, X):
    """Retourne la matrice des probabilités P(Y=c | X=x^i)."""
    return self.softmax(X @ self.Theta.T)

  def predict(self, X):
    """Définition 4.2 (Chapitre 5) : f(x^i) = argmax_c (theta^c)^T x^i."""
    logits = X @ self.Theta.T
    return np.argmax(logits, axis=1)