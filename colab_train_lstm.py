"""Latih LSTM harian di Google Colab dan ekspor inferensi tanpa TensorFlow."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("beban_listrik_asli.csv"))
    parser.add_argument("--output", type=Path, default=Path("lstm_inference.npz"))
    parser.add_argument("--time-steps", type=int, default=7)
    parser.add_argument("--units", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.time_steps, args.units, args.epochs, args.batch_size) < 1:
        raise ValueError("time-steps, units, epochs, dan batch-size harus positif.")

    try:
        from tensorflow.keras import Sequential
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Input, LSTM
    except ImportError as error:
        raise ImportError("Jalankan skrip ini di Google Colab dengan TensorFlow tersedia.") from error

    data = pd.read_csv(args.data)
    columns = {str(column).strip().lower(): column for column in data.columns}
    date_column = next(
        (columns[name] for name in ("datetime", "date", "day", "timestamp") if name in columns),
        None,
    )
    load_column = next(
        (columns[name] for name in ("load_kw", "beban_kw", "avg_energy") if name in columns),
        None,
    )
    if date_column is None or load_column is None:
        raise ValueError("CSV harus memiliki kolom datetime/date dan load_kw.")

    data[date_column] = pd.to_datetime(data[date_column], errors="coerce")
    data[load_column] = pd.to_numeric(data[load_column], errors="coerce")
    data = data.dropna(subset=[date_column, load_column]).sort_values(date_column)
    if "kwh" in str(load_column).lower():
        daily = data.groupby(data[date_column].dt.normalize())[load_column].sum()
    else:
        daily = data.groupby(data[date_column].dt.normalize())[load_column].mean()
    values = daily.to_numpy(dtype=np.float32).reshape(-1, 1)

    split_index = int(len(values) * 0.8)
    if split_index <= args.time_steps or split_index >= len(values):
        raise ValueError("Data tidak cukup untuk pembagian 80/20 dan sliding window.")

    scaler = MinMaxScaler()
    scaler.fit(values[:split_index])
    scaled = scaler.transform(values)
    x_all = np.stack(
        [scaled[index - args.time_steps:index] for index in range(args.time_steps, len(scaled))]
    )
    y_all = scaled[args.time_steps:]
    target_indices = np.arange(args.time_steps, len(values))
    train_mask = target_indices < split_index
    test_mask = target_indices >= split_index
    x_train, y_train = x_all[train_mask], y_all[train_mask]
    x_test, y_test = x_all[test_mask], y_all[test_mask]

    model = Sequential(
        [
            Input(shape=(args.time_steps, 1)),
            LSTM(args.units, activation="tanh"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        shuffle=False,
        callbacks=[EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
        verbose=1,
    )

    predicted = scaler.inverse_transform(model.predict(x_test, verbose=0)).reshape(-1)
    actual = scaler.inverse_transform(y_test).reshape(-1)
    error = actual - predicted
    print(f"RMSE: {np.sqrt(np.mean(np.square(error))):.3f} kW")
    print(f"MAE: {np.mean(np.abs(error)):.3f} kW")

    lstm_layer = next(layer for layer in model.layers if isinstance(layer, LSTM))
    dense_layer = next(layer for layer in model.layers if isinstance(layer, Dense))
    lstm_kernel, recurrent_kernel, lstm_bias = lstm_layer.get_weights()
    dense_kernel, dense_bias = dense_layer.get_weights()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        lstm_kernel=lstm_kernel,
        lstm_recurrent_kernel=recurrent_kernel,
        lstm_bias=lstm_bias,
        dense_kernel=dense_kernel,
        dense_bias=dense_bias,
        scaler_scale=scaler.scale_,
        scaler_offset=scaler.min_,
        time_steps=np.asarray(args.time_steps, dtype=np.int64),
    )
    print(f"Model inferensi ringan disimpan ke: {args.output}")


if __name__ == "__main__":
    main()
