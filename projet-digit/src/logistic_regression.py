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
    """Paramètres basés sur le Chapitre 1 - TD1 et TD2:

    - learning_rate : pas initial delta_0
    - n_iterations : nombre maximum d'itérations
    - epsilon : seuil d'arrêt sur la norme du gradient ||grad E(Theta)|| >
    epsilon
    - decay : 'linear' pour delta_k = delta_0 / (k + 1), ou None (pas fixe)
    - momentum : mu dans [0, 1]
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
    
    Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

  def compute_loss(self, G, Y_one_hot):
    # Entropie croisée E(Theta) = - sum_{i,c} y_i^c ln(g_Theta(x^i)_c)
    G_clipped = np.clip(G, 1e-15, 1.0)
    return -np.sum(Y_one_hot * np.log(G_clipped))

  def fit(self, X, y, num_classes=10):
    Y_one_hot = to_one_hot(y, num_classes)

    # Initialisation de Theta 
    self.Theta = np.zeros((num_classes, X.shape[1]))
    Theta_prev = np.copy(self.Theta)

    self.loss_history = []
    self.grad_norm_history = []

    for k in range(self.n_iterations):
      Z = X @ self.Theta.T
      G = self.softmax(Z)

      #Calcul de l'erreur E(Theta_k)
      loss = self.compute_loss(G, Y_one_hot)
      self.loss_history.append(loss)

      #Calcul du gradient
      grad = (G - Y_one_hot).T @ X

      grad_norm = np.linalg.norm(grad)
      self.grad_norm_history.append(grad_norm)
      if grad_norm <= self.epsilon:
        print(f"Convergence atteinte à l'itération {k} (||grad|| = {grad_norm:.6f})")
        break

      if self.decay == "linear":
        delta_k = self.delta_0 / (k + 1)
      else:
        delta_k = self.delta_0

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