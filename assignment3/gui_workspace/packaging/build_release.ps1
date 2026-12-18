param(
    [Parameter(Mandatory = $true)][string]$BasePython,
    [Parameter(Mandatory = $true)][string]$GuiVenv,
    [Parameter(Mandatory = $true)][string]$InferenceVenv,
    [Parameter(Mandatory = $true)][string]$ModelsResults,
    [Parameter(Mandatory = $true)][string]$StagingRoot,
    [string]$OutputRoot = (Join-Path (Split-Path $PSScriptRoot -Parent) "dist"),
    [switch]$SkipPyInstaller
)

# Native tools (PyInstaller/robocopy) write progress to stderr; PowerShell 5 would turn
# stderr into terminating errors under 'Stop'. Every native exit code is checked explicitly.
$ErrorActionPreference = "Continue"
$GuiRoot = (Resolve-Path (Split-Path $PSScriptRoot -Parent)).Path
$BuildVenvPython = Join-Path $GuiVenv "Scripts\python.exe"
$InferSite = Join-Path $InferenceVenv "Lib\site-packages"
if (-not (Test-Path -LiteralPath $BuildVenvPython)) { throw "Missing GUI build python: $BuildVenvPython" }
if (-not (Test-Path -LiteralPath (Join-Path $BasePython "python.exe"))) { throw "Missing base Python: $BasePython" }
if (-not (Test-Path -LiteralPath $InferSite)) { throw "Missing inference site-packages: $InferSite" }
if (-not (Test-Path -LiteralPath $ModelsResults)) { throw "Missing model results root: $ModelsResults" }

function Invoke-Robocopy([string]$Source, [string]$Target, [string[]]$Extra) {
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    $roboArgs = @($Source, $Target, "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NP") + $Extra
    & robocopy.exe @roboArgs | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE): $Source -> $Target" }
}

$ReleaseName = "OralSeg-1.0.0-win64"
$Release = Join-Path $OutputRoot $ReleaseName
if (Test-Path -LiteralPath $Release) { Remove-Item -LiteralPath $Release -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Release | Out-Null

$env:PYTHONDONTWRITEBYTECODE = "1"

if (-not $SkipPyInstaller) {
    $pydist = Join-Path $StagingRoot "dist"
    $pywork = Join-Path $StagingRoot "work"
    $logs = Join-Path $StagingRoot "logs"
    New-Item -ItemType Directory -Force -Path $logs | Out-Null
    foreach ($spec in @("oralseg_gui.spec", "oralseg_cli.spec")) {
        $tag = $spec.Replace(".spec", "")
        $log = Join-Path $logs "$tag.log"
        Write-Host "[build] PyInstaller $spec"
        & $BuildVenvPython -m PyInstaller --noconfirm --clean --log-level WARN `
            --distpath (Join-Path $pywork "dist") --workpath (Join-Path $pywork "work") `
            (Join-Path $PSScriptRoot $spec) *> $log
        if ($LASTEXITCODE -ne 0) {
            Get-Content -LiteralPath $log -Tail 40
            throw "PyInstaller failed for $spec (exit $LASTEXITCODE); full log: $log"
        }
    }
    Invoke-Robocopy (Join-Path $pywork "dist\OralSeg") $Release @()
    $cliDir = Join-Path $pywork "dist\OralSegCli"
    Copy-Item -LiteralPath (Join-Path $cliDir "OralSegCli.exe") -Destination (Join-Path $Release "OralSegCli.exe") -Force
    Invoke-Robocopy (Join-Path $cliDir "_internal_cli") (Join-Path $Release "_internal_cli") @()
}
if (-not (Test-Path -LiteralPath (Join-Path $Release "OralSeg.exe"))) { throw "Missing built GUI exe in $Release" }
if (-not (Test-Path -LiteralPath (Join-Path $Release "OralSegCli.exe"))) { throw "Missing built CLI exe in $Release" }

Write-Host "[build] assembling bundled inference runtime (relocatable copy)"
$runtime = Join-Path $Release "runtime\python"
$exclude = @(
    (Join-Path $BasePython "Doc"), (Join-Path $BasePython "include"), (Join-Path $BasePython "libs"),
    (Join-Path $BasePython "tcl"), (Join-Path $BasePython "Tools"),
    (Join-Path $BasePython "Lib\site-packages")
)
$excludeArgs = @("/XD") + $exclude
Invoke-Robocopy $BasePython $runtime $excludeArgs
Invoke-Robocopy $InferSite (Join-Path $runtime "Lib\site-packages") @("/MT:8")
$runtimePython = Join-Path $runtime "python.exe"
& $runtimePython -c "import torch, nnunetv2, SimpleITK, nibabel; print('runtime', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'nnunet', nnunetv2.__version__ if hasattr(nnunetv2,'__version__') else '2.8.1')"
if ($LASTEXITCODE -ne 0) { throw "Bundled runtime failed import/CUDA check" }

Write-Host "[build] copying and verifying release model weights"
$expected = [ordered]@{
    "Dataset113_ToothFairy2_coarse\nnUNetTrainer__nnUNetPlans__3d_fullres\dataset.json" = "39f2d8cc2de2e7c6cad8638a3ebf0f97bb02fd9915aca4f13edf85f7b1a6a822"
    "Dataset113_ToothFairy2_coarse\nnUNetTrainer__nnUNetPlans__3d_fullres\plans.json" = "e8891fe2188d14accd9c60d8b9b0f82e45347bb0fe66bf489e83975db6cfe720"
    "Dataset113_ToothFairy2_coarse\nnUNetTrainer__nnUNetPlans__3d_fullres\fold_0\checkpoint_best.pth" = "fb640245a987a51f039ae83b5738fd86dc1549969d9c356dfa2ff3ef13e5fbfd"
    "Dataset115_ToothFairy2TeethOnly\nnUNetTrainer_ClassBalancedToothExtended__nnUNetPlansTooth__3d_fullres\dataset.json" = "a55dd1d05c4ebfa69f4200ac2ed03ef51b1e1847bc316e6e80c0c95ae1dda3c5"
    "Dataset115_ToothFairy2TeethOnly\nnUNetTrainer_ClassBalancedToothExtended__nnUNetPlansTooth__3d_fullres\plans.json" = "7f930e9dae58f1d9eaef23d3f9f2265274c0d21b1d45dfbe6e740b34abbcd2ba"
    "Dataset115_ToothFairy2TeethOnly\nnUNetTrainer_ClassBalancedToothExtended__nnUNetPlansTooth__3d_fullres\fold_0\checkpoint_final.pth" = "34af227fc49b830e1be882823d292e03e44d4de0d79be25c043594d45c0fe5cc"
}
$modelsDst = Join-Path $Release "models\unified36-coarse-fine-v1.0"
$manifestRows = @()
foreach ($rel in $expected.Keys) {
    $src = Join-Path $ModelsResults $rel
    $dst = Join-Path $modelsDst $rel
    if (-not (Test-Path -LiteralPath $src)) { throw "Missing model file: $src" }
    New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst -Force
    $actual = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected[$rel]) { throw "Model SHA-256 mismatch: $dst expected $($expected[$rel]) actual $actual" }
    $manifestRows += ("{0}  {1}" -f $actual, ($rel.Replace("\", "/")))
    Write-Host "  verified $rel"
}
$manifestRows | Set-Content -LiteralPath (Join-Path $Release "MODEL_MANIFEST.sha256") -Encoding ascii
New-Item -ItemType Directory -Force -Path (Join-Path $Release "models\_nnunet_scratch\raw"), (Join-Path $Release "models\_nnunet_scratch\preprocessed"), (Join-Path $Release "config") | Out-Null
Copy-Item -LiteralPath (Join-Path $GuiRoot "config\preprocess.json") -Destination (Join-Path $Release "config\preprocess.json") -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "DELIVERY_README.txt") -Destination (Join-Path $Release "DELIVERY_README.txt") -Force
foreach ($lock in @("requirements.lock.txt", "requirements-inference.lock.txt")) {
    $lockPath = Join-Path $GuiRoot $lock
    if (-not (Test-Path -LiteralPath $lockPath)) { throw "Missing lock file: $lockPath" }
    Copy-Item -LiteralPath $lockPath -Destination (Join-Path $Release $lock) -Force
}

Write-Host "[build] writing BUILD_INFO.json and SHA256SUMS.txt"
& $BuildVenvPython -X utf8 (Join-Path $PSScriptRoot "write_build_info.py") `
    --release $Release --runtime-python $runtimePython `
    --app-version "1.0.0" --interface-version "v2" --delivery-id "oralseg-win64-v1.0.0"
if ($LASTEXITCODE -ne 0) { throw "write_build_info failed" }
& $BuildVenvPython -X utf8 (Join-Path $PSScriptRoot "make_manifest.py") $Release
if ($LASTEXITCODE -ne 0) { throw "make_manifest failed" }
$total = (Get-ChildItem -LiteralPath $Release -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("[build] done: {0} ({1:N0} MB)" -f $Release, ($total / 1MB))
