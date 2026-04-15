"""Model definitions for XGBoost and BiLSTM."""

from __future__ import annotations

def build_xgb_model(**kwargs):
    """Build and return an XGBoost model (scikit-learn API)."""

    try:
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for XGB models. Install with `pip install xgboost`."
        ) from exc

    task = kwargs.pop("task", "classification")

    if task == "classification":
        return XGBClassifier(eval_metric="logloss", **kwargs)
    else:
        return XGBRegressor(**kwargs)


def build_bilstm_model(
    input_shape: tuple[int, int],
    units: int = 32,
    dropout: float = 0.3,
    output_dim: int = 1,
    task: str = "regression",
    learning_rate: float = 1e-3,
):
    """Build a simple BiLSTM model for sequence data."""

    try:
        from tensorflow.keras import Input, Model
        from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout
        from tensorflow.keras.optimizers import Adam
    except ImportError as exc:
        raise ImportError(
            "tensorflow is required for BiLSTM models. Install with `pip install tensorflow`."
        ) from exc

    inp = Input(shape=input_shape, name="sequence_input")
    x = Bidirectional(LSTM(units, return_sequences=False))(inp)
    x = Dropout(dropout)(x)

    if task == "classification":
        activation = "sigmoid" if output_dim == 1 else "softmax"
        out = Dense(output_dim, activation=activation, name="output")(x)
        loss = "binary_crossentropy" if output_dim == 1 else "sparse_categorical_crossentropy"
        metrics = ["accuracy"]
    else:
        out = Dense(output_dim, activation="linear", name="output")(x)
        loss = "mse"
        metrics = ["mae"]

    model = Model(inputs=inp, outputs=out, name="bilstm_model")
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss=loss, metrics=metrics)
    return model
