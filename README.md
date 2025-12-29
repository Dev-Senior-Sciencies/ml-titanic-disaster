# 🚢 Titanic Survival Prediction (Machine Learning)

Projeto de Machine Learning supervisionado para prever sobrevivência de passageiros do Titanic, utilizando redes neurais, engenharia de features, validação cruzada e otimização de hiperparâmetros.

## 🎯 Problema de Negócio

Prever quais passageiros sobreviveram ao naufrágio do Titanic com base em características demográficas, socioeconômicas e familiares.

O objetivo deste projeto é:

> **Prever a probabilidade de sobrevivência de um passageiro**, com base em dados como classe, sexo, idade, tarifa paga e estrutura familiar.

- **Tipo de problema:** Classificação binária
- **Target:** `Survived`
  - **1** → sobreviveu
  - **0** → não sobreviveu

## 🎯 Objetivos do Projeto

- Construir um pipeline completo de ML
- Maximizar ROC-AUC no cross-validation
- Aplicar feature engineering eficaz
- Otimizar hiperparâmetros via validação cruzada
- Gerar submission competitiva para Kaggle

## 🔬 Abordagem Técnica

### ✅ Tipo de Aprendizado

- **Supervisionado**

### ✅ Modelo Final

- **Neural Network (TensorFlow / Keras)**

### ✅ Validação

- **Stratified K-Fold Cross-Validation**
- **Seleção de lambda (L2 regularization) via ROC-AUC**

## 🛠️ Feature Engineering

Foram criadas features derivadas para capturar padrões de sobrevivência:

### 👑 Título do Passageiro

```python
Title = extrair_titulo(Name)
# Mr, Mrs, Miss, Master, Rare
```

- Indica status social e idade aproximada

### 👨‍👩‍👧‍👦 Estrutura Familiar

```python
FamilySize = SibSp + Parch + 1
IsAlone = (FamilySize == 1)
```

### 🏠 Localização no Navio

```python
CabinLetter = primeira_letra(Cabin)
# A, B, C, D, E, F, G, T, Unknown
```

### 💰 Poder Aquisitivo

```python
FareLog = log1p(Fare)
```

- Reduz impacto de outliers na tarifa

Essas features aumentaram significativamente o poder preditivo do modelo.

## 🔧 Pré-processamento

| Tipo de Feature                           | Tratamento       |
| ----------------------------------------- | ---------------- |
| **Binárias** (`Sex`, `IsAlone`)           | MinMaxScaler     |
| **Categóricas** (`Pclass`, `Title`, etc.) | One-Hot Encoding |
| **Numéricas** (`Age`, `FareLog`, etc.)    | MinMaxScaler     |

Pipeline criado com `ColumnTransformer`.

## 📊 Métricas Utilizadas

- **ROC-AUC** → métrica principal para cross-validation
- **Accuracy** → métrica de submission Kaggle
- **Cross-Validation** → 5-fold stratified

## 🎯 Otimização de Hiperparâmetros

Testados diferentes valores de regularização L2:

```python
lambdas = [0, 1e-5, 1e-4, 5e-4, 1e-3]
```

Selecionado via **cross-validation** maximizando ROC-AUC.

## 📈 Resultados Finais

| Métrica                  | Valor       |
| ------------------------ | ----------- |
| **Score Kaggle**         | **0.77990** |
| **Ranking Global**       | **~4000**   |
| **Cross-Validation AUC** | **~0.85**   |
| **Melhor Lambda**        | **5e-04**   |

## 🔍 Insights do Modelo

### Fatores Mais Importantes para Sobrevivência:

1. **Sexo** → "Mulheres e crianças primeiro"
2. **Classe** → Acesso privilegiado aos botes salva-vidas
3. **Título** → Status social (Mrs, Miss > Mr)
4. **Idade** → Crianças tiveram prioridade
5. **Tarifa** → Indicador de poder aquisitivo

### Padrões Descobertos:

- Passageiros da 1ª classe tiveram ~3x mais chances de sobreviver
- Mulheres tiveram ~4x mais chances que homens
- Famílias pequenas (2-4 pessoas) tiveram melhores taxas de sobrevivência
- Títulos nobres (Master, Mrs) foram preditivos

## 📊 Dataset

### Fonte

**Kaggle - Titanic: Machine Learning from Disaster**  
https://www.kaggle.com/c/titanic ↗

> Dados históricos dos passageiros do RMS Titanic (1912)

### Características:

- **891 amostras** de treino
- **418 amostras** de teste
- **12 features** originais
- **Classes balanceadas** (~60% não sobreviveu, ~40% sobreviveu)

## ⚙️ Setup

### Pré-requisitos

- **Python 3.10+**
- **Git**

### Instalação

```bash
git clone https://github.com/Dev-Senior-Sciencies/ml-titanic-disaster
cd ml-titanic-disaster
python -m venv .env
```

**# Linux / Mac**

```bash
source .env/bin/activate
```

**# Windows**

```bash
.env\Scripts\activate
```

```bash
pip install -r requirements.txt
```

### Execução

```bash
cd src
python train.py
```

## 💻 Tecnologias Utilizadas

- **Python**
- **TensorFlow / Keras**
- **Scikit-learn**
- **Pandas / NumPy**
- **Matplotlib**
- **OmegaConf**

## 📁 Estrutura do Projeto

```
ml-titanic-disaster/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── notebooks/
│   ├── train-atual-nn.ipynb
│   └── train-atual-nn-documented.ipynb
├── src/
│   ├── config.yml
│   ├── feature_engineering.py
│   ├── neural_model.py
│   └── train.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 🏆 Competição Kaggle

Este projeto foi desenvolvido para a competição **Titanic: Machine Learning from Disaster**.

### Resultados Alcançados:

- **Score**: 0.77990
- **Posição**: ~4000 / 15000+ participantes
- **Percentil**: Top 27%

### Estratégias que Funcionaram:

1. **Feature Engineering** cuidadosa (títulos, família)
2. **Regularização L2** para prevenir overfitting
3. **Cross-validation** robusta para seleção de hiperparâmetros
4. **Arquitetura simples** mas eficaz da rede neural

## 👨💻 Autor

**Samuel Lucas Gonçalves Santana**  
Data Scientist | Machine Learning | Python

## 📊 Status do Projeto

✅ **Completo**  
✅ **Pronto para portfólio**  
✅ **Padrão profissional de Data Science**  
✅ **Score competitivo no Kaggle**
