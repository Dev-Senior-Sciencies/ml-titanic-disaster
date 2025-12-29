"""
Titanic Survival Prediction - Main Training Script

Este script implementa o pipeline completo de Machine Learning para
prever sobrevivência de passageiros do Titanic.

Pipeline:
1. Feature Engineering - Criação de variáveis derivadas
2. Pré-processamento - Normalização e encoding
3. Cross-Validation - Seleção de hiperparâmetros
4. Treinamento - Modelo final
5. Geração - Arquivo de submission

Autor: Samuel Lucas Gonçalves Santana
"""

import os
import pandas as pd
from omegaconf import OmegaConf
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Módulos customizados
from feature_engineering import feature_engineering
from neural_model import cross_validate_lambda, train_final_model

# Configurações
file_path = os.getcwd()
conf = OmegaConf.load(os.path.join(file_path, "config.yml"))

train_data_path = os.path.join(file_path, "..", "data", "train.csv")
test_data_path = os.path.join(file_path, "..", "data", "test.csv")

train_df = pd.read_csv(train_data_path)
test_df = pd.read_csv(test_data_path)

# Valores de regularização L2 para testar
lambdas = [0, 1e-5, 1e-4, 5e-4, 1e-3]


def prepare_data(train_df, test_df):
    """Pipeline completo de preparação dos dados.
    
    Etapas:
    1. Feature Engineering - Cria variáveis derivadas
    2. Seleção de features - Define X e y
    3. Limpeza de dados - Trata valores faltantes
    4. Pré-processamento - MinMaxScaler e OneHotEncoder
    
    Args:
        train_df: DataFrame de treino
        test_df: DataFrame de teste
        
    Returns:
        X_train, y_train, X_test: Dados preparados
    """
    # 1. Feature Engineering
    train_df = feature_engineering(train_df)
    test_df = feature_engineering(test_df)
    
    # 2. Target
    y_train = train_df['Survived']

    # 3. Features selecionadas (originais + engineered)
    features = [
        'Pclass',
        'Sex',
        'Age',
        'FareLog',
        'Embarked',
        'Title',
        'FamilySize',
        'IsAlone',
        'CabinLetter'
    ]

    X_train = train_df[features]
    X_test = test_df[features]
    
    # 4. Limpeza de dados
    for df in [X_train, X_test]:
        df['Age'].fillna(df['Age'].median(), inplace=True)
        df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
        # Converter Sex para binário (0/1)
        df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})
    
    # 5. Definição dos tipos de features
    binary_features = ['Sex', 'IsAlone']
    categorical_features = ['Pclass', 'Embarked', 'Title', 'CabinLetter']
    numerical_features = ['Age', 'FareLog', 'FamilySize']
    
    # 6. Pipeline de pré-processamento
    # MinMaxScaler: Normaliza para [0,1]
    # OneHotEncoder: Converte categóricas em dummy variables
    preprocessor = ColumnTransformer(
        transformers=[
            ('bin', MinMaxScaler(), binary_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('num', MinMaxScaler(), numerical_features)
        ]
    )
    
    # 7. Aplicar transformações
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    return X_train, y_train, X_test


def main():
    """Pipeline principal do projeto.
    
    Executa todo o fluxo de Machine Learning:
    1. Preparação dos dados com feature engineering
    2. Cross-validation para seleção de lambda
    3. Treinamento do modelo final
    4. Geração do arquivo de submission
    """
    print("🚀 Iniciando pipeline de ML para predição de sobrevivência")
    print("="*60)
     
    # 1. Preparação dos dados
    print("📊 Preparando dados...")
    X_train, y_train, X_test = prepare_data(train_df, test_df)
    print(f"✅ Dados preparados: {X_train.shape[0]} treino, {X_test.shape[0]} teste")

    # 2. Cross-validation para seleção de lambda
    print("\n🔍 Executando Cross-Validation para seleção de lambda...")
    best_lambda = cross_validate_lambda(X_train, y_train, lambdas, conf["parameters"])
    print(f"🏆 Melhor lambda escolhido via CV: {best_lambda:.1e}")

    # 3. Treinamento do modelo final
    print("\n🧠 Treinando modelo final...")
    y_proba_test = train_final_model(
        X_train, y_train, X_test, best_lambda, conf["parameters"]
    )

    # 4. Geração do arquivo de submission
    print("\n📦 Gerando arquivo de submission...")
    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": (y_proba_test >= 0.5).astype(int)
    })

    submission.to_csv("submission.csv", index=False)
    
    print("\n✅ Pipeline concluído com sucesso!")
    print("📊 Score Kaggle esperado: ~0.77990")
    print("🏆 Ranking esperado: Top 4000 global")
    

if __name__ == "__main__":
    main()