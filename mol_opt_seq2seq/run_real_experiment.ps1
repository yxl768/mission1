param(
    [Parameter(Mandatory = $true)]
    [string]$ZincCsv,
    [int]$MaxPairs = 30000,
    [int]$Epochs = 30
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
$Python = 'D:\Anaconda3\envs\py310\python.exe'

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python 3.10 environment was not found at $Python"
}
if (-not (Test-Path -LiteralPath $ZincCsv)) {
    throw "ZINC CSV was not found: $ZincCsv"
}

Set-Location $ProjectRoot
& $Python -c "import torch, rdkit, selfies, pandas, yaml, matplotlib; print('Dependencies OK')"
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }

& $Python scripts/prepare_data.py --input $ZincCsv --max-pairs $MaxPairs
if ($LASTEXITCODE -ne 0) { throw 'Pair construction failed.' }

$Config = Get-Content configs/laptop_gru.yaml -Raw
$Config = $Config -replace 'epochs: 30', "epochs: $Epochs"
Set-Content configs/laptop_gru.local.yaml $Config -Encoding utf8

& $Python scripts/train.py --config configs/laptop_gru.local.yaml
if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }

& $Python scripts/evaluate.py --checkpoint runs/gru_qed/best.pt --split test --beam-size 5
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed.' }

Write-Host 'Completed. Results are in runs/gru_qed/.'
