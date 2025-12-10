import argparse
import os
import time
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
from tqdm import tqdm


def is_alive_image_row(row):
    """画像付きかどうかの判定"""
    img_url = row.get("image_url", "")
    has_image = row.get("hasImage", False)

    # hasImageが bool / string どちらでも対応
    if isinstance(has_image, (bool, np.bool_)):
        flag = has_image
    else:
        flag = str(has_image).lower() == "true"

    return flag and img_url not in ["", "nan", None, "None"]


def count_rows_if_exists(path):
    """ファイルが存在すれば行数を返し、なければ0"""
    if os.path.exists(path):
        return len(pd.read_csv(path, sep="\t"))
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Scan part of a Fakeddit TSV (train/val/test), download images, "
            "collect alive rows into a master_clean TSV, "
            "and UPDATE the original TSV by removing scanned rows."
        )
    )
    parser.add_argument("tsv_file", type=str, help="input tsv file (e.g. train.tsv, val.tsv, test.tsv)")
    parser.add_argument(
        "--chunk_size", type=int, default=5000,
        help="number of rows to scan per iteration (default: 5000)"
    )
    parser.add_argument(
        "--image_dir", type=str, default="images",
        help="directory to save images (default: images)"
    )
    parser.add_argument(
        "--master_clean", type=str, default=None,
        help="path to master clean tsv (default: <basename>_master_clean.tsv)"
    )
    args = parser.parse_args()

    tsv_path = args.tsv_file
    base = os.path.splitext(os.path.basename(tsv_path))[0]  # train / val / test など

    # master_clean のデフォルト名（train→train_master_clean.tsv など）
    if args.master_clean is None:
        master_path = f"{base}_master_clean.tsv"
    else:
        master_path = args.master_clean

    print(f"Loading: {tsv_path}")
    df_all = pd.read_csv(tsv_path, sep="\t")
    df_all = df_all.replace(np.nan, "", regex=True)
    df_all.fillna("", inplace=True)

    total_rows = len(df_all)
    print(f"Total rows in {tsv_path}: {total_rows}")

    # ---- master_clean の行数を処理開始前に計測 ----
    before_count = count_rows_if_exists(master_path)
    print(f"📌 Before processing: {master_path} has {before_count} rows")

    if total_rows == 0:
        print("❌ TSV is empty. Nothing to scan.")
        return

    # ---- ① チャンクと残りに分割 ----
    chunk_size = min(args.chunk_size, total_rows)
    df_chunk = df_all.iloc[:chunk_size].copy()
    df_remaining = df_all.iloc[chunk_size:].copy()

    print(f"\n🔍 Scanning first {len(df_chunk)} rows of {base}")
    print(f"Remaining after this scan will be: {len(df_remaining)}")

    os.makedirs(args.image_dir, exist_ok=True)

    success_rows = []
    failed_count = 0

    pbar = tqdm(total=len(df_chunk), desc=f"Downloading chunk from {base}")

    for _, row in df_chunk.iterrows():
        img_id = row.get("id", "")
        img_url = row.get("image_url", "")

        # 画像なし or URL壊れ → 捨てる
        if not is_alive_image_row(row):
            failed_count += 1
            pbar.update(1)
            continue

        out_path = os.path.join(args.image_dir, f"{img_id}.jpg")

        # すでに存在すれば成功扱い
        if os.path.exists(out_path):
            success_rows.append(row)
            pbar.update(1)
            continue

        # ダウンロード
        try:
            urllib.request.urlretrieve(img_url, out_path)
            time.sleep(0.1)
            success_rows.append(row)
        except Exception:
            failed_count += 1

        pbar.update(1)

    pbar.close()

    print(f"\n✅ Alive images downloaded: {len(success_rows)}")
    print(f"❌ Dead / skipped rows    : {failed_count}")

    # ---- ② 成功した行だけ DataFrame に ----
    df_clean_chunk = pd.DataFrame(success_rows)

    if len(df_clean_chunk) > 0:
        df_clean_chunk["image_path"] = df_clean_chunk["id"].astype(str).apply(
            lambda x: os.path.join(args.image_dir, f"{x}.jpg")
        )

    # ---- ③ master_clean に追記 ----
    added_count = 0

    if len(df_clean_chunk) > 0:
        if os.path.exists(master_path):
            df_master = pd.read_csv(master_path, sep="\t")
            df_concat = pd.concat([df_master, df_clean_chunk], ignore_index=True)
            df_concat = df_concat.drop_duplicates(subset="id")
            df_concat.to_csv(master_path, sep="\t", index=False)

            added_count = len(df_concat) - len(df_master)

        else:
            df_clean_chunk.to_csv(master_path, sep="\t", index=False)
            added_count = len(df_clean_chunk)

        print(f"📁 Master clean updated: {master_path}")
        print(f"   ➕ Added {added_count} new rows")
    else:
        print("⚠ No successful rows to add to master_clean TSV.")

    # ---- 更新後の master_clean 行数 ----
    after_count = count_rows_if_exists(master_path)
    print(f"📌 After processing: {master_path} now has {after_count} rows")

    # ---- ④ 元のTSVを更新（スキャンした chunk を削除）----
    df_remaining.to_csv(tsv_path, sep="\t", index=False)
    print(f"\n✏️ Updated {tsv_path}: remaining rows = {len(df_remaining)}")

    print("\n✨ DONE: Next run will continue from the updated TSV ✨")


if __name__ == "__main__":
    main()
