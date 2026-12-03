import torch
import torch.nn as nn
from transformers import AutoModel, BertConfig, BertModel, ConvNextConfig, ConvNextModel


class ConvNeXtVisionEncoder(nn.Module):
    """ConvNeXt-Tiny backbone with shallow high-res skip branches (112x112, 224x224)."""

    def __init__(
        self,
        vision_type: str = "facebook/convnext-tiny-224",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if pretrained:
            self.backbone = AutoModel.from_pretrained(vision_type, output_hidden_states=True)
        else:
            # Offline config matching ConvNeXt-Tiny channel dims [96, 192, 384, 768]
            cfg = ConvNextConfig(
                num_channels=3,
                depths=[3, 3, 9, 3],
                hidden_sizes=[96, 192, 384, 768],
                out_features=["stage1", "stage2", "stage3", "stage4"],
            )
            self.backbone = ConvNextModel(cfg)

        self.shallow112 = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.shallow224 = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)

        skip224 = self.shallow224(image)  # B x 24 x 224 x 224
        skip112 = self.shallow112(image)  # B x 48 x 112 x 112

        out = self.backbone(image, output_hidden_states=True, return_dict=True)
        # hidden_states[0] is stem output; hidden_states[1..4] are stages 1..4
        feats = out.hidden_states[1:5]

        return {
            "skip224": skip224,
            "skip112": skip112,
            "f0": feats[0],  # B x 96  x 56 x 56
            "f1": feats[1],  # B x 192 x 28 x 28
            "f2": feats[2],  # B x 384 x 14 x 14
            "f3": feats[3],  # B x 768 x 7  x 7
        }


class FrozenBiomedBERTEncoder(nn.Module):
    """Frozen BiomedBERT text encoder returning token embeddings and attention mask."""

    def __init__(
        self,
        bert_type: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if pretrained:
            self.model = AutoModel.from_pretrained(bert_type, output_hidden_states=True)
        else:
            # Offline config matching BERT-base (768-d)
            cfg = BertConfig(hidden_size=768, num_hidden_layers=2, num_attention_heads=12, intermediate_size=3072)
            self.model = BertModel(cfg)

        for p in self.model.parameters():
            p.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        return {
            "tokens": out.hidden_states[-1],  # B x L x 768
            "attention_mask": attention_mask, # B x L
        }
