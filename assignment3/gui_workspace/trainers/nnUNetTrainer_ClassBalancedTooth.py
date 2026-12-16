"""nnU-Net trainer with globally balanced tooth-class patch sampling."""
import pickle
from pathlib import Path

import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import (
    NonDetMultiThreadedAugmenter,
    SingleThreadedAugmenter,
    get_allowed_n_proc_DA,
    infer_dataset_class,
    nnUNetDataLoader,
    nnUNetTrainer,
)


class ClassBalancedToothDataLoader(nnUNetDataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.case_ids_by_label = {label: [] for label in range(1, 33)}
        properties_dir = Path(self._data.source_folder)
        for case in self.indices:
            with open(properties_dir / f"{case}.pkl", "rb") as file:
                class_locations = pickle.load(file).get("class_locations", {})
            for label in self.case_ids_by_label:
                locations = class_locations.get(label)
                if locations is not None and len(locations):
                    self.case_ids_by_label[label].append(case)

        self.sampleable_labels = [
            label for label, cases in self.case_ids_by_label.items() if cases
        ]
        missing_labels = sorted(set(self.case_ids_by_label) - set(self.sampleable_labels))
        if missing_labels:
            raise RuntimeError(f"No training cases contain tooth labels: {missing_labels}")
        self.target_class_per_item = []
        self.bbox_call_index = 0

    def get_indices(self):
        self.target_class_per_item = []
        selected_cases = []
        for _ in range(self.batch_size):
            label = int(np.random.choice(self.sampleable_labels))
            case = str(np.random.choice(self.case_ids_by_label[label]))
            self.target_class_per_item.append(label)
            selected_cases.append(case)
        self.bbox_call_index = 0
        return selected_cases

    def get_bbox(self, data_shape, force_fg, class_locations, overwrite_class=None, verbose=False):
        if not force_fg:
            raise RuntimeError("Class-balanced tooth sampling requires foreground sampling for every patch")
        if self.bbox_call_index >= len(self.target_class_per_item):
            raise RuntimeError("Sampling target and batch item count do not match")
        target_class = self.target_class_per_item[self.bbox_call_index]
        self.bbox_call_index += 1
        return super().get_bbox(
            data_shape,
            force_fg,
            class_locations,
            overwrite_class=target_class,
            verbose=verbose,
        )


class nnUNetTrainer_ClassBalancedTooth(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        if device is None:
            device = torch.device("cuda")
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 400

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        train_transforms = self.get_training_transforms(
            patch_size,
            rotation_for_DA,
            deep_supervision_scales,
            mirror_axes,
            do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label,
        )
        val_transforms = self.get_validation_transforms(
            deep_supervision_scales,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label,
        )

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = ClassBalancedToothDataLoader(
            dataset_tr,
            self.batch_size,
            initial_patch_size,
            patch_size,
            self.label_manager,
            oversample_foreground_percent=1.0,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=train_transforms,
            probabilistic_oversampling=False,
        )
        dl_val = nnUNetDataLoader(
            dataset_val,
            self.batch_size,
            patch_size,
            patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling,
        )

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            train_generator = SingleThreadedAugmenter(dl_tr, None)
            val_generator = SingleThreadedAugmenter(dl_val, None)
        else:
            train_generator = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr,
                transform=None,
                num_processes=allowed_num_processes,
                num_cached=max(6, allowed_num_processes // 2),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
            val_generator = NonDetMultiThreadedAugmenter(
                data_loader=dl_val,
                transform=None,
                num_processes=max(1, allowed_num_processes // 2),
                num_cached=max(3, allowed_num_processes // 4),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )

        next(train_generator)
        next(val_generator)
        return train_generator, val_generator


class nnUNetTrainer_ClassBalancedToothSmoke(nnUNetTrainer_ClassBalancedTooth):
    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 2


class nnUNetTrainer_ClassBalancedToothExtended(nnUNetTrainer_ClassBalancedTooth):
    """Resume the balanced-tooth checkpoint for 200 additional epochs."""

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 0.001
        self.num_epochs = 600
