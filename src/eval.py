# src/eval.py
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoTokenizer, BertTokenizer
from sklearn.metrics import accuracy_score, f1_score, classification_report

from .dataset import FakedditDataset
from .model import MultimodalFakeNewsModel


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    base_dir = os.path.dirname(os.path.dirname(__file__))
    # data_dir = os.path.join(base_dir, "data", "fakeddit")
    model_dir = os.path.join(base_dir, "models", "saved")
    data_dir = os.path.join(base_dir, "data", "jp_sns")
    test_df = pd.read_csv(os.path.join(data_dir, "jp_test.csv"))


    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    tokenizer = AutoTokenizer.from_pretrained(
        "cl-tohoku/bert-base-japanese"
    )

    test_df = pd.read_csv(os.path.join(data_dir, "jp_test.csv"))
    test_ds = FakedditDataset(test_df, tokenizer, image_transform)
    test_loader = DataLoader(test_ds, batch_size=8)

    model = MultimodalFakeNewsModel()
    model.load_state_dict(torch.load(os.path.join(model_dir, "fakeddit_multimodal.pt"),
                                     map_location=device))
    model.to(device)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in test_loader:
            preds = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["image"].to(device)
            )
            pred_label = (preds > 0.5).float().cpu().numpy()
            y_pred.extend(pred_label)
            y_true.extend(batch["label"].numpy())

    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred)

    print("=== Test Results ===")
    print("Accuracy:", acc)
    print("F1-score:", f1)
    print("\nDetail:")
    print(classification_report(y_true, y_pred, digits=4))


if __name__ == "__main__":
    main()
