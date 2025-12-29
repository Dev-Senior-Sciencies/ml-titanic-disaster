def prepare_data(df, params):
    # ===============================
    # TARGET
    # ===============================
    y = df['Survived']

    # ===============================
    # FEATURES
    # ===============================
    X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']].copy()
    
    # Limpeza de dados
    X['Age'].fillna(X['Age'].median(), inplace=True)
    X['Fare'].fillna(X['Fare'].median(), inplace=True)
    X['Embarked'].fillna(X['Embarked'].mode()[0], inplace=True)
    
    # ===============================
    # DEFINIÇÃO DOS TIPOS
    # ===============================
    categorical_features = ['Sex', 'Embarked']
    numerical_features = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
    
    # ===============================
    # PREPROCESSAMENTO
    # ===============================
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), categorical_features),
            ('num', MinMaxScaler(), numerical_features)
        ]
    )
    
    # ===============================
    # SPLIT
    # ===============================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=y
    )
    
    # ===============================
    # TRANSFORMAR DADOS
    # ===============================
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    return X_train, X_test, y_train, y_test

def train_final_model(X_train, X_test, y_train, y_test, best_lambda, params):
    model = Sequential([
        Dense(64, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(best_lambda)),
        Dense(32, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(best_lambda)),
        Dense(1, activation='linear')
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

    # Predição final
    logits = model(X_test)
    y_proba = tf.nn.sigmoid(logits).numpy().ravel()

    auc = roc_auc_score(y_test, y_proba)
    print(f"📊 Neural Network ROC-AUC: {auc:.4f}")

    return y_proba, auc

def main():
    # Carregar dados do Titanic
    data_path = os.path.join(file_path, "..", "data", "train.csv")
    df = pd.read_csv(data_path)
    
    # 1. Preparação dos dados
    X_train, X_test, y_train, y_test = prepare_data(df, conf["parameters"])

    # 2. Cross-validation para seleção de lambda
    best_lambda = cross_validate_lambda(X_train, y_train, lambdas, conf["parameters"])

    print(f"🏆 Melhor lambda escolhido via CV: {best_lambda:.1e}")

    # 3. Treinamento do modelo final
    nn_proba, _ = train_final_model(
        X_train, X_test, y_train, y_test, best_lambda, conf["parameters"]
    )

if __name__ == "__main__":
    main()