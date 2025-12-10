import os
import pandas as pd
from tqdm import tqdm
from PIL import Image, UnidentifiedImageError


BASE_DIR = os.path.dirname(__file__)  # data/fakeddit ディレクトリ


def check_and_clean_split(split_name: str):
    """
    train / val / test それぞれについて:
      - *_clean.csv を読み込み
      - images/<id>.jpg を実際に開いてチェック
      - 壊れている / 無い画像の行を除外
      - *_clean_filtered.csv として保存
    """
    csv_path = os.path.join(BASE_DIR, f"{split_name}_clean.csv")
    if not os.path.exists(csv_path):
        print(f"[{split_name}] {csv_path} not found. Skip.")
        return

    print(f"\n[{split_name}] Loading: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"[{split_name}] Total rows before cleaning: {len(df)}")

    bad_indices = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"[{split_name}] Checking images"):
        img_id = str(row["id"])
        # 実際のファイルパスは data/fakeddit/images/<id>.jpg と仮定
        img_path = os.path.join(BASE_DIR, "images", f"{img_id}.jpg")

        try:
            with Image.open(img_path) as img:
                img.verify()  # 画像として壊れていないかチェック
        except (FileNotFoundError, UnidentifiedImageError, OSError) as e:
            bad_indices.append(idx)

    print(f"[{split_name}] Bad rows (missing/broken images): {len(bad_indices)}")

    # 壊れている行を削除
    df_clean = df.drop(index=bad_indices).copy()
    df_clean.reset_index(drop=True, inplace=True)

    # image_path を統一フォーマットにしておく（後で train.py 側で使いやすいように）
    df_clean["image_path"] = df_clean["id"].astype(str).apply(
        lambda x: f"data/fakeddit/images/{x}.jpg"
    )

    out_path = os.path.join(BASE_DIR, f"{split_name}_clean_filtered.csv")
    df_clean.to_csv(out_path, index=False)

    print(f"[{split_name}] Rows after cleaning: {len(df_clean)}")
    print(f"[{split_name}] ✅ Saved cleaned CSV to: {out_path}")


def main():
    for split in ["train", "val", "test"]:
        check_and_clean_split(split)


if __name__ == "__main__":
    main()
