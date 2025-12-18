# src/train.py

import os
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import BertTokenizer
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from .dataset import FakedditDataset
from .model import MultimodalFakeNewsModel
from transformers import AutoTokenizer

def get_device():
    """Mac M2 の MPS を優先的に使う"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def train():
    # ======= 基本設定 =======
    device = get_device()
    print(f"🔧 Using device: {device}")

    BATCH_SIZE = 8        # MacBook なら 4〜8 くらいが安全
    NUM_EPOCHS = 8        # 最初は小さめから
    LR = 2e-5

    # プロジェクトのルートディレクトリを取得
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data", "fakeddit")
    model_dir = os.path.join(base_dir, "models", "saved")
    os.makedirs(model_dir, exist_ok=True)

    # ======= 画像の前処理 =======
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # ======= テキスト用トークナイザ（英語BERT） =======
    # ※ 後で日本語対応にするときはここを bert-base-japanese などに変える
    tokenizer = AutoTokenizer.from_pretrained(
        "cl-tohoku/bert-base-japanese"
    )

    # ======= データ読み込み =======
    # train_csv = os.path.join(data_dir, "train_clean.csv")
    # val_csv   = os.path.join(data_dir, "val_clean.csv")
    data_dir = os.path.join(base_dir, "data", "jp_sns")
    train_csv = os.path.join(data_dir, "jp_train.csv")
    val_csv   = os.path.join(data_dir, "jp_val.csv")

    print(f"📂 Loading train data from: {train_csv}")
    print(f"📂 Loading val   data from: {val_csv}")

    train_df = pd.read_csv(train_csv)
    val_df   = pd.read_csv(val_csv)

    print(f"   👉 train samples: {len(train_df)}")
    print(f"   👉 val   samples: {len(val_df)}")

    # ======= image_path を絶対パスに補正する =======
    def fix_image_paths(df):
        def _fix(p):
            p = str(p)
            # すでに絶対パスならそのまま
            if p.startswith("/"):
                return p
            # "data/..." 形式ならプロジェクトルートからの相対パスとみなす
            if p.startswith("data/"):
                return os.path.join(base_dir, p)
            # それ以外（"images/..." だけなど）は data/fakeddit 配下とみなす
            return os.path.join(data_dir, p)

        df["image_path"] = df["image_path"].apply(_fix)
        return df

    train_df = fix_image_paths(train_df)
    val_df   = fix_image_paths(val_df)

    # ======= Dataset に渡す =======

    train_ds = FakedditDataset(train_df, tokenizer, image_transform)
    val_ds   = FakedditDataset(val_df,   tokenizer, image_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    # ======= モデル・損失関数・最適化手法 =======
    model = MultimodalFakeNewsModel().to(device)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    print("\n🚀 Start training")
    print("============================")

    # ======= 学習ループ =======
    global_step = 0
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        # tqdm で進捗バー付き
        train_bar = tqdm(train_loader, desc=f"[Epoch {epoch+1}/{NUM_EPOCHS}][Train]")

        for step, batch in enumerate(train_bar, start=1):
            global_step += 1
            optimizer.zero_grad()

            preds = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["image"].to(device),
            )

            loss = criterion(preds, batch["label"].to(device))
            loss.backward()
            optimizer.step()

            # ロスを蓄積
            epoch_loss += loss.item()

            # tqdm の右側に loss を表示
            train_bar.set_postfix(loss=loss.item())

            # 必要なら、Nステップごとに明示的なログも出す（オプション）
            # if step % 100 == 0:
            #     print(f"Epoch {epoch+1}, Step {step}, Loss {loss.item():.4f}")

        avg_train_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - start_time
        print(f"\n🧮 Epoch {epoch+1} finished.")
        print(f"   Train Loss: {avg_train_loss:.4f}")
        print(f"   Time      : {elapsed:.1f} sec")

        # ======= 検証 =======
        model.eval()
        val_losses = []
        y_true, y_pred = [], []

        val_bar = tqdm(val_loader, desc=f"[Epoch {epoch+1}/{NUM_EPOCHS}][Val]")

        with torch.no_grad():
            for batch in val_bar:
                preds = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["image"].to(device),
                )
                loss = criterion(preds, batch["label"].to(device))
                val_losses.append(loss.item())

                pred_label = (preds > 0.5).float().cpu().numpy()
                y_pred.extend(pred_label)
                y_true.extend(batch["label"].numpy())

                val_bar.set_postfix(loss=loss.item())

        avg_val_loss = sum(val_losses) / len(val_losses)
        val_acc = accuracy_score(y_true, y_pred)
        val_f1  = f1_score(y_true, y_pred)

        print(f"\n📊 Validation result (Epoch {epoch+1}):")
        print(f"   Val Loss : {avg_val_loss:.4f}")
        print(f"   Val Acc  : {val_acc:.4f}")
        print(f"   Val F1   : {val_f1:.4f}")
        print("============================")

    # ======= モデル保存 =======
    save_path = os.path.join(model_dir, "fakeddit_multimodal.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n💾 Model saved to: {save_path}")


if __name__ == "__main__":
    train()
