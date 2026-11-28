
import torch
import torch.nn as nn


class CustomTextTransformer(nn.Module):
    def __init__(
        self,
        vocab_size=16000,
        max_length=256,
        embedding_dim=256,
        num_heads=4,
        num_layers=4,
        feedforward_dim=1024,
        dropout=0.2,
        num_classes=2,
        pad_id=0,
    ):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )

        self.pad_id = pad_id
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id,
        )
        self.position_embedding = nn.Embedding(
            max_length,
            embedding_dim,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

        # Explicitly initialize all learnable weights from scratch.
        self.apply(self._initialize_weights)

        # Padding token must remain a zero vector.
        with torch.no_grad():
            self.token_embedding.weight[self.pad_id].zero_()

    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.MultiheadAttention):
            if module.in_proj_weight is not None:
                nn.init.xavier_uniform_(module.in_proj_weight)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)

        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask):
        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.position_embedding.num_embeddings:
            raise ValueError("Input exceeds configured maximum sequence length.")

        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0).expand(batch_size, -1)

        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        # True means a token should be ignored by the encoder.
        padding_mask = attention_mask == 0

        x = self.encoder(
            x,
            src_key_padding_mask=padding_mask,
        )

        x = self.final_norm(x)

        # Use the [CLS] representation for classification.
        cls_representation = x[:, 0, :]

        return self.classifier(cls_representation)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = CustomTextTransformer().to(device)

    dummy_ids = torch.randint(
        1, 16000, (2, 256), device=device
    )
    dummy_mask = torch.ones_like(dummy_ids)

    with torch.no_grad():
        output = model(dummy_ids, dummy_mask)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"Device: {device}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("All model weights initialized from scratch.")
