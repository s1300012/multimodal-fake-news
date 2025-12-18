# src/model.py
import torch
import torch.nn as nn
from transformers import BertModel, ViTModel

class TextEncoder(nn.Module):
    def __init__(self, model_name="cl-tohoku/bert-base-japanese"):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # (batch, 768)
        return cls

class ImageEncoder(nn.Module):
    def __init__(self, model_name="google/vit-base-patch16-224"):
        super().__init__()
        self.vit = ViTModel.from_pretrained(model_name)

    def forward(self, pixel_values):
        out = self.vit(pixel_values=pixel_values)
        cls = out.last_hidden_state[:, 0, :]  # (batch, 768)
        return cls

class MultimodalFakeNewsModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_encoder = TextEncoder()
        self.image_encoder = ImageEncoder()

        # 🔒 Freeze ViT (IMPORTANT)
        for p in self.image_encoder.parameters():
            p.requires_grad = False

        fusion_dim = 768 + 768  # text + image

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, input_ids, attention_mask, image):
        text_feat = self.text_encoder(input_ids, attention_mask)
        img_feat = self.image_encoder(image)
        fused = torch.cat([text_feat, img_feat], dim=1)
        out = self.classifier(fused)
        return out.squeeze(1)  # (batch,)
