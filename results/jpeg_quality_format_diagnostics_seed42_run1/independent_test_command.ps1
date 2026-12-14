param(
    [Parameter(Mandatory=$true)][string]$CompleteTestRoot,
    [Parameter(Mandatory=$true)][string]$CompleteTestManifest,
    [int]$ExpectedCount = 200,
    [int]$ExpectedHuman = 100,
    [string]$Output = 'outputs/jpeg_independent_six_models_run1'
)

# Run from the repository root only after the full test inventory is reviewed.
# This uses the existing six models. No training, tuning, or downloads occur.
.venv-format/Scripts/python.exe -m experiments.evaluate_jpeg_independent `
    --test-root $CompleteTestRoot `
    --test-manifest $CompleteTestManifest `
    --expected-count $ExpectedCount --expected-human $ExpectedHuman `
    --models-root outputs/jpeg_quality_replacement_seed42_run1 `
    --training-results results/jpeg_quality_replacement_seed42_run1 `
    --reference-manifest data/manifests/jpeg_quality_replacement_seed42/dataset.csv `
    --reference-split data/splits/jpeg_quality_replacement_seed42/split_seed42.csv `
    --resnet-cache data/cache/torch/hub `
    --cache data/cache/jpeg_independent_six_models `
    --device cuda --batch-size 16 `
    --output $Output --execute

if ($LASTEXITCODE -ne 0) { throw 'Independent evaluation did not complete.' }
