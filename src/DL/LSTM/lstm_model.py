
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class SpamLSTM(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        n_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()

        self.bidirectional = bidirectional

        # Chuyển các từ thành vector
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
        )

        # Lớp LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Số chiều đầu vào của lớp phân loại
        fc_in_dim = hidden_dim * 2 if bidirectional else hidden_dim

        self.fc = nn.Linear(fc_in_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor
    ) -> torch.Tensor:

        # Chuyển token thành vector embedding
        embedded = self.dropout(self.embedding(x))

        # Bỏ qua các vị trí padding khi đưa dữ liệu vào LSTM
        packed_embedded = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # Huấn luyện LSTM
        _, (hidden, _) = self.lstm(packed_embedded)

        # Lấy hidden state cuối cùng
        if self.bidirectional:
            hidden_final = torch.cat(
                (hidden[-2, :, :], hidden[-1, :, :]),
                dim=1
            )
        else:
            hidden_final = hidden[-1, :, :]

        # Phân loại tin nhắn
        logits = self.fc(self.dropout(hidden_final))

        return logits.squeeze(1)
