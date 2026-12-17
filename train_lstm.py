"""Melatih model LSTM univariat untuk peramalan beban listrik harian."""

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from src.predictor import create_sequences, load_load_series


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=project_dir / "dataset" / "beban_listrik_asli.csv",
        help="Lokasi CSV dengan tanggal/waktu dan kolom beban daya.",
    )
    parser.add_argument("--time-steps", type=int, default=7)
    parser.add_argument("--units", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", type=Path, default=project_dir / "lstm_model.keras")
    parser.add_argument("--scaler", type=Path, default=project_dir / "scaler.pkl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.time_steps < 1 or args.units < 1 or args.epochs < 1 or args.batch_size < 1:
        raise ValueError("time-steps, units, epochs, dan batch-size harus bernilai positif.")

    try:
        from tensorflow.keras import Sequential
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Input, LSTM
    except ImportError as error:
        raise ImportError(
            "TensorFlow belum terpasang. Jalankan `python -m pip install -r requirements.txt`."
        ) from error

    data = load_load_series(args.data)
    values = data["avg_energy"].to_numpy(dtype=np.float32).reshape(-1, 1)
    unit = data.attrs.get("unit", "kW")

    split_index = int(len(values) * 0.8)
    if split_index <= args.time_steps or len(values) <= split_index:
        raise ValueError("Data tidak cukup untuk sliding window dan evaluasi model.")

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(values[:split_index])
    scaled_values = scaler.transform(values)
    x_all, y_all = create_sequences(scaled_values, args.time_steps)
    target_indices = np.arange(args.time_steps, len(values))
    train_mask = target_indices < split_index
    test_mask = target_indices >= split_index
    x_train, y_train = x_all[train_mask], y_all[train_mask]
    x_test, y_test = x_all[test_mask], y_all[test_mask]

    model = Sequential(
        [
            Input(shape=(args.time_steps, 1)),
            LSTM(args.units),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mae")
    early_stopping = EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )
    model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        shuffle=False,
        callbacks=[early_stopping],
        verbose=1,
    )

    predicted_scaled = model.predict(x_test, verbose=0)
    predicted = scaler.inverse_transform(predicted_scaled).reshape(-1)
    actual = scaler.inverse_transform(y_test).reshape(-1)
    errors = actual - predicted
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    mae = float(np.mean(np.abs(errors)))

    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.scaler.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    with args.scaler.open("wb") as scaler_file:
        pickle.dump(scaler, scaler_file)

    print(f"Model disimpan ke: {args.model}")
    print(f"Scaler disimpan ke: {args.scaler}")
    print(f"RMSE: {rmse:.4f} {unit}")
    print(f"MAE: {mae:.4f} {unit}")


if __name__ == "__main__":
    main()
