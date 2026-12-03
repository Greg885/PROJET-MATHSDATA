import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_and_prepare_data(test_size=0.2, random_state=42):
  digits = load_digits()
  X_raw = digits.data 
  y_raw = digits.target

  # Découpage Train / Test (stratifié pour garder la même proportion de chaque chiffre)
  X_train_raw, X_test_raw, y_train, y_test = train_test_split(
      X_raw, y_raw, test_size=test_size, random_state=random_state, stratify=y_raw
  )

  # Standardisation : x_norm = (x - mean) / std
  mean = np.mean(X_train_raw, axis=0)
  std = np.std(X_train_raw, axis=0)
  # Éviter la division par zéro pour les pixels toujours noirs (std == 0)
  std_safe = np.where(std == 0, 1.0, std)

  X_train_norm = (X_train_raw - mean) / std_safe
  X_test_norm = (X_test_raw - mean) / std_safe

  X_train = np.hstack([np.ones((X_train_norm.shape[0], 1)), X_train_norm])
  X_test = np.hstack([np.ones((X_test_norm.shape[0], 1)), X_test_norm])

  return X_train, X_test, y_train, y_test, X_test_raw


def to_one_hot(y, num_classes=10):
  N = y.shape[0]
  Y_one_hot = np.zeros((N, num_classes))
  Y_one_hot[np.arange(N), y] = 1.0
  return Y_one_hot