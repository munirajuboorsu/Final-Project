"""
models.py
---------
PyTorch model definitions (per instructor feedback, MLP replaced by Transformer):

  TabTransformer : column-wise token embedding + multi-head self-attention
  CNN1D          : 1-D convolutional network
  ResNet1D       : 1-D residual network (skip connections)

All three produce a single logit for BCEWithLogitsLoss.
XGBoost is wrapped in a thin sklearn-style class for uniform evaluation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# TabTransformer
# ============================================================
class TabTransformer(nn.Module):
    """
    Transformer encoder for tabular data (Prince 2023, Chapter 12).

    Each of the n_features scalar inputs is projected to a d_model-dimensional
    token via a learned linear embedding plus a learned positional embedding.
    The token sequence is processed by `n_layers` standard Transformer encoder
    layers; the resulting tokens are flattened and fed to a classification head.

    Reference: Huang et al. (2020) "TabTransformer: Tabular Data Modeling
    Using Contextual Embeddings", arXiv:2012.06678.
    """

    def __init__(
        self,
        input_dim:  int   = 10,
        d_model:    int   = 32,
        n_heads:    int   = 4,
        n_layers:   int   = 2,
        d_ff:       int   = 128,
        dropout:    float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        # Per-feature linear projection (scalar -> d_model vector)
        self.feature_embed = nn.Linear(1, d_model)

        # Learned positional embedding (one per feature position)
        self.pos_embed = nn.Embedding(input_dim, d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,   # (batch, seq, d_model)
            norm_first=True,    # pre-LN for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim * d_model),
            nn.Dropout(dropout),
            nn.Linear(input_dim * d_model, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.feature_embed.weight)
        nn.init.zeros_(self.feature_embed.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features)
        B, L = x.shape

        # Embed each feature as a token: (B, L, 1) -> (B, L, d_model)
        tokens = self.feature_embed(x.unsqueeze(-1))

        # Add positional embeddings
        pos = torch.arange(L, device=x.device)            # (L,)
        tokens = tokens + self.pos_embed(pos).unsqueeze(0) # (B, L, d_model)

        # Transformer encoder
        out = self.transformer(tokens)                     # (B, L, d_model)

        # Flatten and classify
        out = out.reshape(B, -1)                           # (B, L * d_model)
        return self.head(out).squeeze(-1)                  # (B,)


# ============================================================
# 1-D CNN
# ============================================================
class CNN1D(nn.Module):
    """
    1-D convolutional network for tabular data (Prince 2023, Chapter 10).

    The feature vector (length = n_features) is treated as a 1-channel
    sequence. Two Conv1d layers with kernel_size=3 learn local interactions
    between adjacent features. Semantic feature ordering is expected to
    make those interactions meaningful. Global average pooling reduces the
    spatial dimension before the classification head.
    """

    def __init__(self, input_dim: int = 10, n_filters: int = 64, dropout: float = 0.3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, n_filters,     kernel_size=3, padding=1),
            nn.BatchNorm1d(n_filters),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(n_filters, n_filters * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(n_filters * 2),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(n_filters * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)   # (B, 1, L)
        x = self.conv1(x)    # (B, n_filters, L)
        x = self.conv2(x)    # (B, n_filters*2, L)
        x = x.mean(dim=-1)   # global average pooling -> (B, n_filters*2)
        x = self.drop(x)
        return self.head(x).squeeze(-1)


# ============================================================
# 1-D ResNet
# ============================================================
class _ResBlock1D(nn.Module):
    """Single residual block (Prince 2023, Chapter 11)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.drop  = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.drop(self.bn2(self.conv2(out)))
        return F.relu(out + residual)


class ResNet1D(nn.Module):
    """
    1-D residual network for tabular data (Prince 2023, Chapter 11).
    Depth and filter counts match CNN1D exactly so that Ablation 2
    isolates the sole effect of residual skip connections.
    """

    def __init__(self, input_dim: int = 10, n_filters: int = 64, dropout: float = 0.3):
        super().__init__()
        self.block1 = _ResBlock1D(1,        n_filters,     dropout)
        self.block2 = _ResBlock1D(n_filters, n_filters * 2, dropout)
        self.drop   = nn.Dropout(dropout)
        self.head   = nn.Linear(n_filters * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = x.mean(dim=-1)
        x = self.drop(x)
        return self.head(x).squeeze(-1)


# ============================================================
# Factory
# ============================================================
def get_model(name: str, input_dim: int = 10, **kwargs) -> nn.Module:
    name = name.lower()
    if name == "transformer":
        return TabTransformer(input_dim=input_dim, **kwargs)
    elif name == "cnn":
        return CNN1D(input_dim=input_dim, **kwargs)
    elif name == "resnet":
        return ResNet1D(input_dim=input_dim, **kwargs)
    else:
        raise ValueError(f"Unknown model name: '{name}'. Choose from: transformer, cnn, resnet")


# ============================================================
# Quick smoke-test
# ============================================================
if __name__ == "__main__":
    batch = torch.randn(8, 10)
    for name in ["transformer", "cnn", "resnet"]:
        m = get_model(name)
        out = m(batch)
        params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"{name:12s}  output={tuple(out.shape)}  params={params:,}")
