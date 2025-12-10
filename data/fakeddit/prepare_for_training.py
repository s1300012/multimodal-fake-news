import pandas as pd
import os

BASE_DIR = os.path.dirname(__file__)

def prepare_split(split_name: str):
    tsv_path = os.path.join(BASE_DIR, f"{split_name}_master_clean.tsv")
    if not os.path.exists(tsv_path):
        print(f"[{split_name}] {tsv_path} not found, skip.")
        return

    print(f"[{split_name}] Loading {tsv_path}")
    df = pd.read_csv(tsv_path, sep="\t")

    # テキスト列: clean_title を使う（無ければ title にフォールバック）
    if "clean_title" in df.columns:
        df["text"] = df["clean_title"]
    else:
        df["text"] = df["title"]

    # ラベル列: 2_way_label を使う（0/1のはず）
    df["label"] = df["2_way_label"]

    # 画像パス列: すでに image_path があればそれを使う
    # なければ id から組み立てる
    if "image_path" in df.columns:
        df["image_path"] = df["image_path"]
    else:
        df["image_path"] = df["id"].astype(str).apply(
            lambda x: f"data/fakeddit/images/{x}.jpg"
        )

    # 必要な列だけ残す
    df_out = df[["id", "text", "label", "image_path"]].copy()

    out_csv = os.path.join(BASE_DIR, f"{split_name}_clean.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"[{split_name}] -> {out_csv} ({len(df_out)} rows)")


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        prepare_split(split)
