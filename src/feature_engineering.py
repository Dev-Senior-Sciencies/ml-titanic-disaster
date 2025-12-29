"""
Titanic Survival Prediction - Feature Engineering Module

Este módulo implementa todas as transformações de features
para melhorar o poder preditivo do modelo.

Autor: Samuel Lucas Gonçalves Santana
"""

import numpy as np
import pandas as pd


def create_title_feature(df):
    """Extrai título do nome do passageiro.
    
    Títulos indicam status social e podem ser preditivos
    para sobrevivência (mulheres e crianças primeiro).
    
    Args:
        df: DataFrame com coluna 'Name'
        
    Returns:
        df: DataFrame com nova coluna 'Title'
    """
    df['Title'] = df['Name'].str.extract(r',\s*([^\.]+)\.', expand=False)

    # Agrupa títulos raros
    rare_titles = [
        'Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr',
        'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'
    ]

    df['Title'] = df['Title'].replace(rare_titles, 'Rare')

    # Padroniza variações
    df['Title'] = df['Title'].replace({
        'Mlle': 'Miss',
        'Ms': 'Miss',
        'Mme': 'Mrs'
    })
 
    return df


def create_family_features(df):
    """Cria features relacionadas à família.
    
    Tamanho da família e se viaja sozinho podem
    influenciar as chances de sobrevivência.
    
    Args:
        df: DataFrame com colunas 'SibSp' e 'Parch'
        
    Returns:
        df: DataFrame com novas colunas 'FamilySize' e 'IsAlone'
    """
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    return df


def create_cabin_features(df):
    """Extrai informações da cabine.
    
    A letra da cabine indica o deck e pode
    estar relacionada à proximidade dos botes.
    
    Args:
        df: DataFrame com coluna 'Cabin'
        
    Returns:
        df: DataFrame com nova coluna 'CabinLetter'
    """
    df['Cabin'] = df['Cabin'].fillna('Unknown')
    df['CabinLetter'] = df['Cabin'].str[0]
    return df


def create_fare_log(df):
    """Aplica transformação logarítmica na tarifa.
    
    Reduz o impacto de outliers e melhora
    a distribuição da variável.
    
    Args:
        df: DataFrame com coluna 'Fare'
        
    Returns:
        df: DataFrame com nova coluna 'FareLog'
    """
    df['FareLog'] = np.log1p(df['Fare'])
    return df


def feature_engineering(df):
    """Pipeline completo de feature engineering.
    
    Aplica todas as transformações de features
    para melhorar o poder preditivo do modelo.
    
    Args:
        df: DataFrame original
        
    Returns:
        df: DataFrame com features engineered
    """
    df = df.copy()

    df = create_title_feature(df)
    df = create_family_features(df)
    df = create_cabin_features(df)
    df = create_fare_log(df)

    return df