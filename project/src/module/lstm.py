"""Two-layer multivariate LSTM with a direct 28-day output head."""
from .neural import NeuralForecaster


class Forecaster(NeuralForecaster):
    name = "lstm"

    def build(self, channels):
        from torch import nn

        class Network(nn.Module):
            forecasting_interface = "encoder_only"

            def __init__(self):
                super().__init__()
                self.encoder = nn.LSTM(channels, 64, num_layers=2, dropout=.1, batch_first=True)
                self.head = nn.Linear(64, 28 * channels)

            def forward(self, x):
                _, (hidden, _) = self.encoder(x)
                return self.head(hidden[-1]).reshape(len(x), 28, channels)

        return Network()
