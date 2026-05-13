import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset


def load_data(path):
    df = pd.read_csv(path)

    df = df.copy()
    df = df[df["arr_flights"] > 0]

    df["delay_rate"] = df["arr_del15"] / df["arr_flights"]

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-" + df["month"].astype(str)
    )

    df["month"] = df["date"].dt.month

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df = df.sort_values("date")

    df["delay_rate_lag1"] = df["delay_rate"].shift(1)
    df["delay_rate_lag2"] = df["delay_rate"].shift(2)
    df["carrier_delay_lag1"] = df["carrier_delay"].shift(1)
    df["weather_delay_lag1"] = df["weather_delay"].shift(1)
    
    df = df.dropna()

    return df


def create_sequences(data, seq_length=50):
    X = []

    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])

    return np.array(X)


def prepare_data(df):

    seq_length = 50

    features = [
    "delay_rate",
    "carrier_delay",
    "weather_delay",
    "nas_delay",
    "late_aircraft_delay",
    "arr_flights",
    "delay_rate_lag1",
    "delay_rate_lag2",
    "carrier_delay_lag1",
    "weather_delay_lag1",
    "month_sin",
    "month_cos"
    ]
    series = df[features].values

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    scaled_features = feature_scaler.fit_transform(series)

    target = series[:, 0].reshape(-1, 1)
    scaled_target = target_scaler.fit_transform(target)

    X = create_sequences(scaled_features, seq_length)

    y = scaled_target[seq_length:]

    split = int(0.8 * len(X))

    X_train = X[:split]
    y_train = y[:split]

    X_test = X[split:]
    y_test = y[split:]

    return X_train, y_train, X_test, y_test, feature_scaler, target_scaler


# LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_size=50, hidden_size=64): 
        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]   
        out = self.fc(out)
        return out


# Train Model
def train_model(X_train, y_train):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_size = X_train.shape[2]
    model = LSTMModel(input_size=input_size).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

  
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    epochs = 30 

    losses = []


    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

       
        avg_loss = total_loss / len(loader) 
        losses.append(avg_loss)
        print(f"Epoch {epoch}, Loss: {total_loss:.6f}, Avg Loss: {avg_loss:.6f}")

    plt.plot(losses)
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()


    return model

# Evaluate
def evaluate(model, X_test, y_test, target_scaler):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()

    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

    preds = model(X_test).detach().cpu().numpy()

    # reshape for scaling
    preds = preds.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)

    dummy_preds = np.zeros((len(preds), 6))
    dummy_y = np.zeros((len(y_test), 6))

    dummy_preds[:, 0] = preds[:, 0]
    dummy_y[:, 0] = y_test[:, 0]

    preds = target_scaler.inverse_transform(preds)
    y_test = target_scaler.inverse_transform(y_test)

    mse = np.mean((preds - y_test) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(preds - y_test))

    print("\nLSTM Model Performance:")
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("MAE :", mae)

    return {"MSE": mse, "RMSE": rmse,  "MAE": mae }, preds, y_test



def plot_results(preds, y_test, zoom_size=50):

    plt.figure(figsize=(10,5))
    plt.plot(y_test, label="Actual")
    plt.plot(preds, label="Predicted")
    plt.title("Full Prediction")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(y_test[:100], label="Actual")
    plt.plot(preds[:100], label="Predicted")
    plt.title("First 100 Points")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(y_test[:200], label="Actual")
    plt.plot(preds[:200], label="Predicted")
    plt.title("First 200 Points")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(y_test[-zoom_size:], label="Actual")
    plt.plot(preds[-zoom_size:], label="Predicted")
    plt.title(f"Last {zoom_size} Points")
    plt.legend()
    plt.show()


import seaborn as sns

def delay_correlation(df):
    cols = [
        "carrier_delay",
        "weather_delay",
        "nas_delay",
        "security_delay",
        "late_aircraft_delay"
    ]

    plt.figure(figsize=(8,6))
    sns.heatmap(
        df[cols].corr(),
        annot=True,
        cmap="Reds",     
        vmin=0, vmax=1   
    )
    plt.title("Correlation Between Delay Causes")
    plt.show()
    

def airline_analysis(df):
    df["delay_rate"] = df["arr_del15"] / df["arr_flights"]

    airline_delay = df.groupby("carrier")["delay_rate"].mean().sort_values(ascending=False)

    airline_delay.head(10).plot(kind="bar", title="Top Airlines by Delay Rate")
    plt.show()


def airport_analysis(df):
    df["delay_rate"] = df["arr_del15"] / df["arr_flights"]

    airport_delay = df.groupby("airport")["delay_rate"].mean().sort_values(ascending=False)

    airport_delay.head(10).plot(kind="bar", title="Top Airports by Delay Rate")
    plt.show()

def airline_airport_heatmap(df):
    df["delay_rate"] = df["arr_del15"] / df["arr_flights"]

    pivot = df.pivot_table(
        values="delay_rate",
        index="carrier",
        columns="airport",
        aggfunc="mean"
    )

    plt.figure(figsize=(12,8))
    sns.heatmap(
        pivot,
        cmap="Reds",   
        linewidths=0.5
    )
    plt.title("Airline vs Airport Delay Heatmap")
    plt.show()


def moving_average_forecast(series, window=12):
    preds = []

    for i in range(window, len(series)):
        avg = np.mean(series[i-window:i])
        preds.append(avg)

    return np.array(preds)

def prepare_ma_data(df, split_ratio=0.8, window=12):
    series = df["delay_rate"].values

    split = int(len(series) * split_ratio)

    train = series[:split]
    test = series[split:]

    preds = moving_average_forecast(series, window)

    test_aligned = series[window:]

    split_preds = int(len(preds) * split_ratio)

    preds_test = preds[split_preds:]
    y_test = test_aligned[split_preds:]

    return preds_test, y_test

def evaluate_ma(preds, y_test):
    mse = np.mean((preds - y_test) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(preds - y_test))

    print("\nMoving Average Performance:")
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("MAE :", mae)

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae
    }


def plot_comparison(lstm_preds, ma_preds, y_test):

    plt.figure(figsize=(10,5))
    plt.plot(y_test, label="Actual")
    plt.plot(lstm_preds, label="LSTM")
    plt.plot(ma_preds, label="Moving Avg")
    plt.title("Full Comparison")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(y_test[:50], label="Actual")
    plt.plot(lstm_preds[:50], label="LSTM")
    plt.plot(ma_preds[:50], label="Moving Avg")
    plt.title("First 50 Points")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(y_test[:100], label="Actual")
    plt.plot(lstm_preds[:100], label="LSTM")
    plt.plot(ma_preds[:100], label="Moving Avg")
    plt.title("First 100 Points")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(y_test[:200], label="Actual")
    plt.plot(lstm_preds[:200], label="LSTM")
    plt.plot(ma_preds[:200], label="Moving Avg")
    plt.title("First 200 Points")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(y_test[-50:], label="Actual")
    plt.plot(lstm_preds[-50:], label="LSTM")
    plt.plot(ma_preds[-50:], label="Moving Avg")
    plt.title("Last 50 Points")
    plt.legend()
    plt.show()


def plot_metrics(lstm_metrics, ma_metrics):
    import matplotlib.pyplot as plt
    import numpy as np

    labels = ["MSE", "RMSE", "MAE"]

    lstm_values = [
        lstm_metrics["MSE"],
        lstm_metrics["RMSE"],
        lstm_metrics["MAE"]
    ]

    ma_values = [
        ma_metrics["MSE"],
        ma_metrics["RMSE"],
        ma_metrics["MAE"]
    ]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(8,5))
    plt.bar(x - width/2, lstm_values, width, label="LSTM")
    plt.bar(x + width/2, ma_values, width, label="Moving Avg")

    plt.xticks(x, labels)
    plt.ylabel("Error")
    plt.title("Model Performance Comparison")
    plt.legend()

    plt.show()


def plot_scaled_comparison(preds, y_test):
    from sklearn.preprocessing import MinMaxScaler
    import matplotlib.pyplot as plt

    scaler = MinMaxScaler()

    y_scaled = scaler.fit_transform(y_test)
    preds_scaled = scaler.transform(preds)

    plt.figure(figsize=(10,5))
    plt.plot(y_scaled, label="Actual (scaled)")
    plt.plot(preds_scaled, label="Predicted (scaled)")
    plt.title("Pattern Comparison (Scaled)")
    plt.legend()
    plt.show()


import pandas as pd

def print_metrics_table(lstm_metrics, ma_metrics):

    df = pd.DataFrame([
        ["LSTM", lstm_metrics["MSE"], lstm_metrics["RMSE"], lstm_metrics["MAE"]],
        ["Moving Average", ma_metrics["MSE"], ma_metrics["RMSE"], ma_metrics["MAE"]]
    ], columns=["Model", "MSE", "RMSE", "MAE"])

    print("\n MODEL PERFORMANCE TABLE  \n")
    print(df.to_string(index=False))

    return df


# Main
if __name__ == "__main__":
    path = "Airline_Delay_Cause.csv"

    df = load_data(path)

    # Analysis
    delay_correlation(df)
    airline_analysis(df)
    airport_analysis(df)
    airline_airport_heatmap(df)

    # model
    X_train, y_train, X_test, y_test, feature_scaler, target_scaler = prepare_data(df)

    model = train_model(X_train, y_train)

    # preds, y_test = evaluate(model, X_test, y_test, target_scaler)
    lstm_metrics, preds, y_test = evaluate(model, X_test, y_test, target_scaler)

    # Moving Average baseline
    ma_preds, ma_y_test = prepare_ma_data(df)

    evaluate_ma(ma_preds, ma_y_test)

    # Align LSTM and MA predictions
    min_len = min(len(preds), len(ma_preds))

    plot_comparison(
        preds[-min_len:],
        ma_preds[-min_len:],
        y_test[-min_len:]
    )

    plot_results(preds, y_test)


    ma_preds, ma_y_test = prepare_ma_data(df)
    ma_metrics = evaluate_ma(ma_preds, ma_y_test)

    plot_metrics(lstm_metrics, ma_metrics)
    metrics_table = print_metrics_table(lstm_metrics, ma_metrics)
