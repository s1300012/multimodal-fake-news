from torch.utils.data import Dataset
from PIL import Image, UnidentifiedImageError
import torch

class FakedditDataset(Dataset):
    def __init__(self, df, tokenizer, image_transform):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.image_transform = image_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # --- Text ---
        enc = self.tokenizer(
            row["text"],
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # --- Image ---
        img_path = row["image_path"]
        try:
            img = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, UnidentifiedImageError, OSError) as e:
            print(f"[WARN] Failed to load image: {img_path} ({e}). Using dummy image instead.")
            from PIL import Image as PILImage
            img = PILImage.new("RGB", (224, 224), (0, 0, 0))

        img = self.image_transform(img)

        # --- Label (0/1) ---
        label = torch.tensor(row["label"], dtype=torch.float)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image": img,
            "label": label,
        }
