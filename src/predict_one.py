# src/predict_one.py

import argparse
import os

import torch
from PIL import Image
from torchvision import transforms
from transformers import BertTokenizer

from .model import MultimodalFakeNewsModel


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def load_image(image_path: str):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    return transform(img).unsqueeze(0)  # (1, C, H, W)


def main():
    parser = argparse.ArgumentParser(
        description="Predict fake/real for a single text+image pair"
    )
    parser.add_argument("--text", type=str, required=True, help="input news text")
    parser.add_argument("--image_path", type=str, required=True, help="path to image file")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="path to trained model (.pt). Default: models/saved/fakeddit_multimodal.pt",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"🔧 Using device: {device}")

    # ----- パス補正 -----
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isabs(args.image_path):
        image_path = os.path.join(base_dir, args.image_path)
    else:
        image_path = args.image_path

    print(f"🖼  Image path: {image_path}")
    print(f"📝 Text      : {args.text[:80]}{'...' if len(args.text) > 80 else ''}")

    # ----- Tokenizer & Image -----
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    enc = tokenizer(
        args.text,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    image_tensor = load_image(image_path)

    # ----- モデル読み込み -----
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

    # ----- 推論 -----
    with torch.no_grad():
        preds = model(
            input_ids.to(device),
            attention_mask.to(device),
            image_tensor.to(device),
        )
        prob_fake = float(preds.item())
        prob_real = 1.0 - prob_fake

    label = "Fake" if prob_fake >= 0.5 else "Real"

    print("\n=== Prediction Result ===")
    print(f"Prob(Fake): {prob_fake:.4f}")
    print(f"Prob(Real): {prob_real:.4f}")
    print(f"Predicted : {label}")


if __name__ == "__main__":
    main()
