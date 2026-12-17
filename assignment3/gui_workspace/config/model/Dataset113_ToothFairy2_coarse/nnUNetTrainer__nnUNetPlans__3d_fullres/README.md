# ToothFairy2 coarse model (5 classes)

This bundle contains the nnU-Net v2 inference checkpoint and the configuration files required to load it:
- Dataset113_ToothFairy2_coarse/nnUNetTrainer__nnUNetPlans__3d_fullres/dataset.json
- .../plans.json
- .../fold_0/checkpoint_best.pth

## Compatibility

- Tested locally with Python 3.13.14, nnU-Net v2.8.1, PyTorch 2.11.0+cu128, and an NVIDIA GeForce RTX 5060 Laptop GPU (8 GiB).
- Uses fold 0 and checkpoint_best.pth; the checkpoint is about 235 MiB.
- The tested input convention is a single-channel NIfTI volume named *_0000.nii.gz. The model uses nnU-Net's stored preprocessing plan; do not independently normalize or resample input data.

## Load with nnU-Net

After extracting this archive, point model_folder below at the 
nUNetTrainer__nnUNetPlans__3d_fullres directory:

`python
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

predictor = nnUNetPredictor(
    tile_step_size=0.5,
    use_gaussian=True,
    use_mirroring=True,
    perform_everything_on_device=False,
    device="cuda",
    verbose=False,
)
predictor.initialize_from_trained_model_folder(
    r"<extracted-root>\Dataset113_ToothFairy2_coarse\nnUNetTrainer__nnUNetPlans__3d_fullres",
    use_folds=(0,),
    checkpoint_name="checkpoint_best.pth",
)
`

Then use predictor.predict_from_files(...) with an input list such as [[r"C:\\data\\case001_0000.nii.gz"]]; see the nnU-Net v2 API for its output arguments. Keep all input/output paths ASCII on Windows when using ITK-based readers.

## Label map and limitations

0 background; 1 teeth (all teeth merged into one class); 2 maxilla; 3 mandible; 4 left inferior alveolar canal; 5 right inferior alveolar canal. This model cannot separate individual teeth. Reported patient-level held-out mean Dice: teeth 0.9083 (64 cases), maxilla 0.5947 (23), mandible 0.9789 (70), left canal 0.5723 (70), right canal 0.1241 (70). These are retrospective project results, not a clinical performance guarantee; maxilla and canal labels are for visualization only. No diagnosis or treatment recommendations.

## Integrity

SHA-256 (checkpoint_best.pth): $checkpointHash

## Data rights

The model was trained using ToothFairy2. Local project records note conflicting license metadata for the dataset download and the local dataset configuration. Redistribution and use must comply with the exact terms accompanying the source dataset. This notice does not grant a license to the source dataset or derived material.
