# -*- coding: utf-8 -*-
"""Stage Dataset112 for cloud training with a physically separate held-out test set."""
import argparse
import json
import os
import shutil


def read_cases(path):
    with open(path, encoding="utf-8-sig") as f:
        cases = [line.strip() for line in f if line.strip()]
    if len(cases) != len(set(cases)):
        raise ValueError(f"Duplicate case IDs in {path}")
    return cases


def list_cases(directory, suffix):
    if not os.path.isdir(directory):
        raise FileNotFoundError(directory)
    return {
        name[:-len(suffix)]
        for name in os.listdir(directory)
        if name.endswith(suffix)
    }


def copy_cases(source_dir, target_dir, cases, suffix):
    os.makedirs(target_dir, exist_ok=True)
    for index, case in enumerate(cases, 1):
        src = os.path.join(source_dir, case + suffix)
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
        shutil.copy2(src, os.path.join(target_dir, case + suffix))
        if index % 50 == 0:
            print(f"  copied {index}/{len(cases)} from {source_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True,
                        help="Dataset112_ToothFairy2 raw dataset directory")
    parser.add_argument("--split-dir", required=True,
                        help="Directory containing 划分_训练/验证/测试.txt")
    parser.add_argument("--output-dir", required=True,
                        help="New empty directory for the cloud upload package")
    args = parser.parse_args()

    source = os.path.abspath(args.dataset_dir)
    output = os.path.abspath(args.output_dir)
    common = os.path.commonpath((source, output))
    if os.path.normcase(common) in (os.path.normcase(source),
                                    os.path.normcase(output)):
        raise ValueError("Output directory must not contain or be inside the source dataset")
    if os.path.exists(output) and os.listdir(output):
        raise FileExistsError(f"Output directory is not empty: {output}")

    splits = {
        name: read_cases(os.path.join(args.split_dir, f"划分_{name}.txt"))
        for name in ("训练", "验证", "测试")
    }
    all_cases = [case for cases in splits.values() for case in cases]
    if len(all_cases) != len(set(all_cases)):
        raise ValueError("Train, validation, and test splits overlap")

    images = list_cases(os.path.join(source, "imagesTr"), "_0000.nii.gz")
    labels = list_cases(os.path.join(source, "labelsTr"), ".nii.gz")
    if images != labels:
        raise ValueError(
            f"Source image/label mismatch: {len(images)} images, {len(labels)} labels"
        )
    if set(all_cases) != images:
        missing = sorted(images - set(all_cases))
        unknown = sorted(set(all_cases) - images)
        raise ValueError(
            f"Split does not cover source data exactly; missing={missing[:5]}, "
            f"unknown={unknown[:5]}"
        )

    source_json = os.path.join(source, "dataset.json")
    with open(source_json, encoding="utf-8-sig") as f:
        dataset = json.load(f)
    label_values = {int(value) for value in dataset["labels"].values()}
    if label_values != set(range(37)):
        raise ValueError("Expected background plus all 36 foreground labels (0..36)")
    if dataset.get("numTraining") != len(images):
        raise ValueError(
            f"dataset.json numTraining={dataset.get('numTraining')} "
            f"but found {len(images)} source cases"
        )

    os.makedirs(output, exist_ok=True)
    staged_dataset = os.path.join(output, os.path.basename(source))
    for subdir in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        os.makedirs(os.path.join(staged_dataset, subdir), exist_ok=True)

    train_val = splits["训练"] + splits["验证"]
    copy_cases(os.path.join(source, "imagesTr"),
               os.path.join(staged_dataset, "imagesTr"),
               train_val, "_0000.nii.gz")
    copy_cases(os.path.join(source, "labelsTr"),
               os.path.join(staged_dataset, "labelsTr"),
               train_val, ".nii.gz")
    copy_cases(os.path.join(source, "imagesTr"),
               os.path.join(staged_dataset, "imagesTs"),
               splits["测试"], "_0000.nii.gz")
    copy_cases(os.path.join(source, "labelsTr"),
               os.path.join(staged_dataset, "labelsTs"),
               splits["测试"], ".nii.gz")

    dataset["numTraining"] = len(train_val)
    with open(os.path.join(staged_dataset, "dataset.json"), "w",
              encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    split_json = [{"train": splits["训练"], "val": splits["验证"]}]
    with open(os.path.join(output, "splits_final.json"), "w",
              encoding="utf-8") as f:
        json.dump(split_json, f, ensure_ascii=False, indent=2)

    print(f"Staged {len(splits['训练'])} train / {len(splits['验证'])} validation "
          f"/ {len(splits['测试'])} held-out test cases.")
    print(f"Foreground labels: {len(label_values) - 1}; output: {output}")


if __name__ == "__main__":
    main()
