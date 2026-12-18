# Rebuild every result in docs/evaluation.md from the raw corpora.
#
# Run from the repository root after installing the package with the deep learning extra:
#     .\scripts\reproduce.ps1
#     .\scripts\reproduce.ps1 -SkipTransformers   (baselines and BiLSTM only, minutes on a CPU)
#
# Downloads the pinned corpora to data\raw\ and writes everything else to data\processed\,
# results\, runs\ and models\, which Git ignores. The transformers need a CUDA GPU to finish in
# reasonable time; on the RTX 3060 laptop the whole script takes roughly an hour.

param(
    [string]$Python = '.\.venv\Scripts\python.exe',
    [switch]$SkipTransformers
)

$ErrorActionPreference = 'Stop'

function Invoke-Step {
    param([string[]]$Arguments)
    Write-Host "`n>> python $($Arguments -join ' ')"
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: python $($Arguments -join ' ')" }
}

# 1. Data: download and verify the corpora, then run the audit notebook, which writes data\processed\
Invoke-Step '-m', 'market_signal.corpora', '--download'
Invoke-Step '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace', 'notebooks\01_data_audit.ipynb'

# 2. Classical baselines, tuned on validation
Invoke-Step '-m', 'market_signal.baselines'

# 3. Deep learning
Invoke-Step '-m', 'market_signal.bilstm'
if (-not $SkipTransformers) {
    Invoke-Step '-m', 'market_signal.transformer', '--checkpoint', 'distilbert-base-uncased', '--name', 'distilbert'
    Invoke-Step '-m', 'market_signal.transformer', '--checkpoint', 'ProsusAI/finbert', '--name', 'finbert'
    Invoke-Step '-m', 'market_signal.transformer', '--checkpoint', 'ProsusAI/finbert', '--name', 'finbert_zero_shot', '--zero-shot'
}

# 4. Comparison tables and notebooks
Invoke-Step '-m', 'market_signal.evaluation'
foreach ($notebook in '02_baselines', '03_deep_learning', '04_transfer_and_errors') {
    Invoke-Step '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace', "notebooks\$notebook.ipynb"
}

Write-Host "`nDone. Clear the outputs of the cells marked 'clear this output before committing' before you commit the notebooks."
