"""
Titanic Survival Prediction - Neural Network Model

Este módulo implementa a rede neural para predição de sobrevivência
incluindo cross-validation e treinamento final.

Autor: Samuel Lucas Gonçalves Santana
"""

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def cross_validate_lambda(X, y, lambdas, params):
    """Seleciona melhor lambda via Cross-Validation.
    
    Testa diferentes valores de regularização L2 e escolhe
    o que maximiza ROC-AUC na validação cruzada.
    
    Args:
        X: Features de treino
        y: Target de treino
        lambdas: Lista de valores lambda para testar
        params: Parâmetros de configuração
    
    Returns:
        best_lambda: Melhor valor de regularização
    """
    skf = StratifiedKFold(
        n_splits=params["cv_folds"],
        shuffle=True,
        random_state=params["random_state"]
    )

    best_lambda = None
    best_auc = -np.inf

    for lambda_ in lambdas:
        aucs = []

        for train_idx, val_idx in skf.split(X, y):

            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # Arquitetura da Rede Neural
            model = tf.keras.Sequential([
                tf.keras.layers.Dense(
                    64,
                    activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l2(lambda_)
                ),
                tf.keras.layers.Dense(
                    32,
                    activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l2(lambda_)
                ),
                tf.keras.layers.Dense(1, activation='linear')
            ])

            model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=params["learning_rate"]
                ),
                loss=tf.keras.losses.BinaryCrossentropy(from_logits=True)
            )

            model.fit(
                X_tr,
                y_tr,
                epochs=params["epochs_cross"],
                verbose=params["verbose"]
            )

            # Predição e cálculo de AUC
            logits = model(X_val)
            y_pred_proba = tf.nn.sigmoid(logits).numpy().ravel()

            auc = roc_auc_score(y_val, y_pred_proba)
            aucs.append(auc)

        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)

        print(f"[CV] λ={lambda_:.5f} | AUC={mean_auc:.4f} ± {std_auc:.4f}")

        if mean_auc > best_auc:
            best_auc = mean_auc
            best_lambda = lambda_

    return best_lambda


def train_final_model(X_train, y_train, X_test, best_lambda, params):
    """Treina modelo final com melhor lambda encontrado.
    
    Args:
        X_train: Features de treino
        y_train: Target de treino
        X_test: Features de teste (Kaggle)
        best_lambda: Melhor regularização encontrada no CV
        params: Parâmetros de configuração
    
    Returns:
        y_proba: Probabilidades preditas para submission
    """

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(best_lambda)),
        tf.keras.layers.Dense(32, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(best_lambda)),
        tf.keras.layers.Dense(1, activation='linear')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=params["learning_rate"]
        ),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True)
    )

    model.fit(
        X_train,
        y_train,
        epochs=params["epochs"],
        verbose=params["verbose"]
    )

    logits = model(X_test)
    y_proba = tf.nn.sigmoid(logits).numpy().ravel()

    return y_proba