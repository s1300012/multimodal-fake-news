# src/eval_file.py

import argparse
import os

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import accuracy_score, f1_score, classification_report
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import BertTokenizer
from tqdm import tqdm

from .model import MultimodalFakeNewsModel


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


class EvalDataset(Dataset):
    """
    評価用 Dataset
    - text, image_path は必須
    - label があれば評価に使う（なくてもOK）
    """

    def __init__(self, df, tokenizer, image_transform, base_dir):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        self.base_dir = base_dir

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, p: str):
        p = str(p)
        # 絶対パスならそのまま
        if os.path.isabs(p):
            return p
        # data/ から始まる場合はプロジェクトルートから
        if p.startswith("data/"):
            return os.path.join(self.base_dir, p)
        # それ以外は、「入力CSVのあるディレクトリ」からの相対パスとして扱う
        return os.path.join(self.base_dir, p)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # --- Text ---
        text = row["text"]
        enc = self.tokenizer(
            text,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # --- Image ---
        raw_path = row["image_path"]
        img_path = self._resolve_path(raw_path)

        try:
            img = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, UnidentifiedImageError, OSError) as e:
            # 壊れた画像・存在しない画像は黒画像に置き換える
            print(f"[WARN] Failed to load image: {img_path} ({e}). Using dummy image.")
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        img = self.image_transform(img)

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image": img,
        }

        if "label" in self.df.columns:
            item["label"] = torch.tensor(row["label"], dtype=torch.float)

        return item


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained multimodal model on an arbitrary CSV file."
    )
    parser.add_argument("--input", type=str, required=True, help="input CSV file path")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="trained model path (.pt). Default: models/saved/fakeddit_multimodal.pt",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="batch size for evaluation (default: 8)",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"🔧 Using device: {device}")

    # ----- 入力ファイル -----
    input_path = args.input
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    print(f"📂 Evaluating on: {input_path}")
    df = pd.read_csv(input_path)

    # 必須カラムチェック
    for col in ["text", "image_path"]:
        if col not in df.columns:
            raise ValueError(f"Input CSV must contain '{col}' column.")

    has_label = "label" in df.columns
    if has_label:
        print("✅ 'label' column found. Will compute Accuracy/F1.")
    else:
        print("⚠ 'label' column NOT found. Will only output predictions.")

    # ----- ベースディレクトリ（パス解決の基準） -----
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_dir = os.path.dirname(os.path.abspath(input_path))

    # 画像パス解決時の基準に、CSV のあるディレクトリも使えるようにしたければここで切り替え
    # 今回はプロジェクトルート(base_dir)を基準にする：
    img_base_dir = base_dir

    # ----- transform & tokenizer -----
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    dataset = EvalDataset(df, tokenizer, image_transform, img_base_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # ----- モデルロード -----
    if args.model_path is None:
        model_path = os.path.join(base_dir, "models", "saved", "fakeddit_multimodal.pt")
    else:
        model_path = args.model_path

    print(f"📦 Loading model from: {model_path}")
    model = MultimodalFakeNewsModel()
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # ----- 推論ループ -----
    all_probs = []
    all_preds = []
    y_true = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            preds = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["image"].to(device),
            )
            prob = preds.cpu().numpy()
            label_pred = (preds > 0.5).float().cpu().numpy()

            all_probs.extend(prob)
            all_preds.extend(label_pred)

            if has_label:
                y_true.extend(batch["label"].numpy())

    # ----- 結果を CSV に書き出し -----
    df["pred_prob_fake"] = [float(p) for p in all_probs]
    df["pred_label"] = [int(p) for p in all_preds]

    out_path = os.path.splitext(input_path)[0] + "_with_pred.csv"
    df.to_csv(out_path, index=False)
    print(f"\n💾 Prediction results saved to: {out_path}")

    # ----- 評価指標 -----
    if has_label:
        acc = accuracy_score(y_true, all_preds)
        f1 = f1_score(y_true, all_preds)

        print("\n=== Evaluation Metrics ===")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1-score: {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_true, all_preds, digits=4))
    else:
        print("\n(No 'label' column found, so metrics were not computed.)")


if __name__ == "__main__":
    main()
