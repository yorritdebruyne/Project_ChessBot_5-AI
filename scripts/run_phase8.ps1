# AI-assisted (Claude): Phase 8 overnight run, final Elo + ablation table
#
# All matches: our engine vs Stockfish UCI_Elo 1800 on a 30+0.5 clock (same setting as the ~1720 measurement of 08/12)
# Every run is one change against the full engine, so the difference with run 1 is what that part is worth
# The 40-game runs use the same 20 openings x 2 colours as the first 40 games of run 1
# Total ~11 h: start in the evening, laptop on the charger, sleep off (stop with Ctrl+C in the morning, every finished run has its own log)
#
# Usage (PyCharm terminal, in Project_ChessBot): powershell -ExecutionPolicy Bypass -File scripts\run_phase8.ps1
# Only one run: powershell -ExecutionPolicy Bypass -File scripts\run_phase8.ps1 -Only no_controller

param([string]$Only = "")

# Plots off (no window that blocks the run)
$env:MPLBACKEND = "Agg"

# match.py needs Stockfish here, stop at once instead of failing after hours
if (-not $env:UCI_ENGINE_PATH) {
    Write-Host "UCI_ENGINE_PATH is not set, set it to the Stockfish exe first"
    exit 1
}

# Same for every run: Stockfish 1800, clock 30+0.5
$common = @("--sf-elo", "1800", "--clock", "30+0.5")
# Full engine = what chess_engine.py plays: network + policy + think controller (+ all of Maarten's search parts)
$full = @("--utility", "nn", "--policy", "nn/policy_weights.npz", "--controller", "fqi")

# Name, number of games, extra arguments (in order of importance: whatever is finished in the morning is the most useful part)
# Combined is last because its games are longest and it was already measured before (08/12)
$runs = @(
    @{ Name = "final";          Games = 80; Args = $full },
    @{ Name = "no_controller";  Games = 40; Args = @("--utility", "nn", "--policy", "nn/policy_weights.npz", "--controller", "none") },
    @{ Name = "no_policy_lmr";  Games = 40; Args = $full + @("--disable", "policy-lmr") },
    @{ Name = "tuned_eval";     Games = 40; Args = @("--utility", "tuned", "--policy", "nn/policy_weights.npz", "--controller", "fqi") },
    @{ Name = "no_selective";   Games = 40; Args = $full + @("--disable", "lmr", "null-move", "policy-lmr", "pvs") },
    @{ Name = "no_tt";          Games = 40; Args = $full + @("--disable", "tt") },
    @{ Name = "no_policy";      Games = 40; Args = @("--utility", "nn", "--controller", "fqi") },
    @{ Name = "no_pawn_extras"; Games = 40; Args = $full + @("--disable", "passed-bonus", "pawn-push") },
    @{ Name = "combined_eval";  Games = 40; Args = @("--utility", "combined", "--policy", "nn/policy_weights.npz", "--controller", "fqi") }
)

foreach ($run in $runs) {
    if ($Only -and $run.Name -ne $Only) { continue }
    $log = "results/phase8_$($run.Name).log"
    Write-Host "=== $($run.Name): $($run.Games) games, $(Get-Date -Format 'HH:mm') -> $log"
    # One run after the other: two matches at the same time would share the CPU and make the clock unfair
    python -m scripts.match --games $run.Games @common @($run.Args) 2>&1 | Tee-Object -FilePath $log
}

Write-Host "=== Phase 8 done $(Get-Date -Format 'HH:mm')"
