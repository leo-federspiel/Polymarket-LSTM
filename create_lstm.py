import torch.nn as nn

class lstm(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size, 
            num_layers=num_layers,   
            batch_first=True,
            dropout=dropout          
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        last_out = lstm_out[:, -1, :]

        out = self.dropout(last_out)
        out = self.fc(out)
        out = self.sigmoid(out)
        return out.squeeze(1)