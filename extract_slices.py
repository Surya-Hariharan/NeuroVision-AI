import os
import json
import numpy as np
import nibabel as nib
import pandas as pd
from tqdm import tqdm

# ========================= CONFIG =========================
RAW_DIR = r"C:\Users\surya\OneDrive\Desktop\Neurovision AI\data\raw\brats2021"
OUTPUT_DIR = r"C:\Users\surya\OneDrive\Desktop\Neurovision AI\data\processed"
SPLITS_PATH = r"C:\Users\surya\OneDrive\Desktop\Neurovision AI\data\splits.json"
TAR_THRESHOLD = 0.01  # 1% tumor area
# ==========================================================


def zscore_normalize(volume):
    mask = volume > 0
    mean = volume[mask].mean()
    std = volume[mask].std()
    normalized = np.zeros_like(volume)
    normalized[mask] = (volume[mask] - mean) / (std + 1e-8)
    return normalized


def compute_tar(mask_slice):
    tumor_pixels = np.sum(mask_slice > 0)
    total_pixels = mask_slice.size
    return tumor_pixels / total_pixels


def main():

    if not os.path.exists(RAW_DIR):
        print("RAW_DIR does not exist.")
        return

    if not os.path.exists(SPLITS_PATH):
        print("splits.json not found.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(SPLITS_PATH, "r") as f:
        splits = json.load(f)

    metadata_records = []

    for split_name, patient_ids in splits.items():

        print(f"\nProcessing {split_name} split...")
        split_folder = os.path.join(OUTPUT_DIR, split_name)
        os.makedirs(split_folder, exist_ok=True)

        for patient_id in tqdm(patient_ids):

            patient_path = os.path.join(RAW_DIR, patient_id)

            flair_path = os.path.join(patient_path, f"{patient_id}_flair.nii.gz")
            seg_path = os.path.join(patient_path, f"{patient_id}_seg.nii.gz")

            if not os.path.exists(flair_path) or not os.path.exists(seg_path):
                continue

            flair_vol = nib.load(flair_path).get_fdata()
            seg_vol = nib.load(seg_path).get_fdata()

            flair_vol = zscore_normalize(flair_vol)

            depth = flair_vol.shape[2]

            for i in range(1, depth - 1):

                mask_slice = seg_vol[:, :, i]
                tar = compute_tar(mask_slice)

                if tar >= TAR_THRESHOLD:
                    label = 1
                elif tar == 0:
                    label = 0
                else:
                    continue  # ignore tiny tumor slices

                stacked_slice = np.stack(
                    [
                        flair_vol[:, :, i - 1],
                        flair_vol[:, :, i],
                        flair_vol[:, :, i + 1],
                    ],
                    axis=0,
                )

                filename = f"{patient_id}_slice_{i:03d}.npy"
                save_path = os.path.join(split_folder, filename)

                np.save(save_path, stacked_slice.astype(np.float32))

                metadata_records.append(
                    {
                        "patient_id": patient_id,
                        "slice_index": i,
                        "split": split_name,
                        "filename": filename,
                        "label": label,
                        "tar": tar,
                    }
                )

    metadata_df = pd.DataFrame(metadata_records)
    metadata_df.to_csv(os.path.join(OUTPUT_DIR, "metadata.csv"), index=False)

    print("\n======================================")
    print("Slice extraction complete.")
    print("Total slices saved:", len(metadata_df))
    print("Metadata saved to metadata.csv")
    print("======================================")


if __name__ == "__main__":
    main()