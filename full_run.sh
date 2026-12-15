#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    cat <<'EOF'
Usage: bash full_run.sh [--check]
Run the full experiment on an NVIDIA CUDA GPU. Use --check to verify the
environment and prepare the isolated sources without training or scoring.
Run the same command after Ctrl+C to resume. Progress and checkpoints live in
data/processed/full_run/ and complete reports are published to results/final/.
Set FULL_RUN_GPU_JOBS or FULL_RUN_CPU_JOBS to tune concurrency (defaults: 4
and up to 16). Reduce GPU jobs if CUDA runs out of memory, then resume.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --check|"") if (( $# > 1 )); then usage >&2; exit 2; fi ;;
    *) usage >&2; exit 2 ;;
esac

command -v uv >/dev/null || { printf '%s\n' 'uv is required and must be on PATH.' >&2; exit 1; }
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run_dir="$PWD/data/processed/full_run"
mkdir -p -- "$run_dir"
exec 9>"$run_dir/run.lock"
flock -n 9 || { printf '%s\n' 'A full run is already active.' >&2; exit 1; }

if ! uv sync --locked --group dl --check; then
    uv sync --locked --group dl
fi

launcher="$run_dir/run.py"
cat > "$launcher.tmp" <<'PYTHON'
import csv
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path


ROOT = Path.cwd()
WORK = ROOT / "data/processed/full_run"
FINAL = ROOT / "results/final"
DEVICE = "cuda"

SUPPORT = r"""
import os
import pickle
from pathlib import Path

from afp import evaluate, io


def _task(path, fn, args):
    if path.is_file():
        with path.open("rb") as src:
            return pickle.load(src)
    result = fn(*args)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as out:
        pickle.dump(result, out, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return result


def checkpointed(name, fn, tasks, jobs):
    folder = io.PROCESSED_DIR / "task_checkpoints" / name
    folder.mkdir(parents=True, exist_ok=True)
    count = sum((folder / f"{i:05}.pkl").is_file() for i in range(len(tasks)))
    print(f"{name}: {count}/{len(tasks)} tasks already checkpointed", flush=True)
    return evaluate.parallel(_task, [(folder / f"{i:05}.pkl", fn, args)
                                      for i, args in enumerate(tasks)], jobs)


def gpu_jobs():
    return int(os.environ["FULL_RUN_GPU_JOBS"])
"""


def replace_once(code, old, new, name):
    if code.count(old) != 1:
        raise RuntimeError(f"{name}: the source changed near {old!r}")
    return code.replace(old, new)


def stage_sources(sandbox, sources):
    """Adapt only the isolated copies, including modules imported by joblib workers."""
    for src in sources:
        rel = src.relative_to(ROOT)
        dst = sandbox / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".py":
            code = src.read_text()
            changes = PATCHES.get(src.name, ())
            for old, new in changes:
                code = replace_once(code, old, new, src.name)
            dst.write_text(code)
        else:
            shutil.copyfile(src, dst)
    (sandbox / "code/full_run_support.py").write_text(SUPPORT)
    shutil.copyfile(Path(__file__), sandbox / "code/full_run_driver.py")
    (sandbox / "data/processed").mkdir(exist_ok=True)
    raw = sandbox / "data/swe-agent-trajectories"
    if not raw.is_symlink():
        raw.symlink_to(ROOT / "data/swe-agent-trajectories", target_is_directory=True)


# These edits never touch the checkout. XGBoost retains the registered hist algorithm and
# CPU prediction path. Extra workers on the GPU use a separate limit from CPU bootstraps.
PATCHES = {
    "03_baselines.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ("parallel(evaluate.boot_task, tasks + cap_tasks, args.jobs)",
         'runner.checkpointed("baselines_bootstrap", evaluate.boot_task, tasks + cap_tasks, args.jobs)'),
    ],
    "04_m1.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ('"tree_method": "hist", "n_jobs": 1', '"tree_method": "hist", "device": "cuda", "n_jobs": 1'),
        ('return ("xgb", m.fit(X, y))', 'm.fit(X, y)\n        m.set_params(device="cpu")\n        return ("xgb", m)'),
        ('test_rows = pl.DataFrame({"instance_id": test_inst, "_i": np.arange(len(test_inst)), "_src": np.full(len(test_inst), -1)})',
         'test_rows = None if X_test is None else pl.DataFrame({"instance_id": test_inst, "_i": np.arange(len(test_inst)), "_src": np.full(len(test_inst), -1)})'),
        ('test_for_fold=lambda k, t: t.with_columns(_src=pl.lit(k)))',
         'test_for_fold=None if test_rows is None else (lambda k, t: t.with_columns(_src=pl.lit(k))))'),
        ('r = run_oof(kind, cfg, X, y, inst, fold, X_test, test_inst)\n    return {"model": model_id, "N": n, "i": i, **r}',
         'r = run_oof(kind, cfg, X, y, inst, fold, None, None)\n    return {"model": model_id, "N": n, "i": i, **r}'),
        ("""need = [(m, n) for (m, n) in designs if MODEL_SPECS[m][1] or (MODEL_SPECS[m][0] == "xgb" and n in SHAP_N)]
    if args.skip_shap:
        need = [(m, n) for (m, n) in need if MODEL_SPECS[m][1]]""", "need = list(designs)"),
        (' and np.array_equal(r["test_folds"], selected[k]["test_folds"])', ""),
        ('D, r = designs[(m, n)], selected[(m, n)]', 'D, r = designs[(m, n)], refits[(m, n)]'),
        ("evaluate.parallel(refit_task, rtasks, args.jobs)",
         'runner.checkpointed("m1_refit", refit_task, rtasks, runner.gpu_jobs())'),
        ("evaluate.parallel(evaluate.boot_task, tasks_b + cap_tasks, args.jobs)",
         'runner.checkpointed("m1_bootstrap", evaluate.boot_task, tasks_b + cap_tasks, args.jobs)'),
        ("out = evaluate.parallel(fn, [tasks[j] for j in order], jobs)",
         '''xgb = [j for j in order if tasks[j][3] == "xgb"]
    lr = [j for j in order if tasks[j][3] == "lr"]
    order = xgb + lr
    out = (runner.checkpointed("m1_grid_xgb", fn, [tasks[j] for j in xgb], runner.gpu_jobs())
           + runner.checkpointed("m1_grid_lr", fn, [tasks[j] for j in lr], jobs))'''),
    ],
    "04d_m1_supplementary.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ('return ("xgb", XGBClassifier(**{**m1.XGB_FIXED, **cfg}).fit(X, y))',
         'model = XGBClassifier(**{**m1.XGB_FIXED, **cfg}).fit(X, y)\n    model.set_params(device="cpu")\n    return ("xgb", model)'),
        ("evaluate.parallel(task, tasks, args.jobs)",
         'runner.checkpointed("m1_supp_wide", task, tasks, runner.gpu_jobs())'),
        ("evaluate.parallel(task, tasks3, args.jobs)",
         'runner.checkpointed("m1_supp_extended", task, tasks3, runner.gpu_jobs())'),
        ("evaluate.parallel(task, refit, args.jobs)",
         'runner.checkpointed("m1_supp_refit", task, refit, runner.gpu_jobs())'),
        ("evaluate.parallel(evaluate.boot_task, tasks_b + cap_tasks, args.jobs)",
         'runner.checkpointed("m1_supp_bootstrap", evaluate.boot_task, tasks_b + cap_tasks, args.jobs)'),
    ],
    "04e_m1_window.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ("evaluate.parallel(oof_task, tasks, train_jobs)",
         'runner.checkpointed("m1_window_grid", oof_task, tasks, train_jobs)'),
        ("evaluate.parallel(boot_task, btasks, args.jobs)",
         'runner.checkpointed("m1_window_bootstrap", boot_task, btasks, args.jobs)'),
    ],
    "04f_m1_trend.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ("S1_KS = (3,)  # S1(5b ②)의 창 k 집합 (P5c-D1)",
         '''S1_KS = (3,)
S1_TREND_KS = (3,)
S1_RECENCY = False

def load_s1():
    global S1_NAME_5B, S1_KS, S1_TREND_KS, S1_RECENCY
    summary = json.loads((m1w.OUT_DIR / "summary.json").read_text())
    if not all(summary["criteria"].values()):
        raise ValueError("Phase 5b recorded incomplete criteria")
    S1_NAME_5B = summary["selection"]["S1"]
    _, windows, S1_RECENCY = m1w.BUNDLES[S1_NAME_5B]
    S1_KS = windows(max(evaluate.N_GRID))
    S1_TREND_KS = S1_KS or features.WINDOW_KS  # P5c-D1 fallback for the official bundle
    return summary'''),
        ("features.alpha_columns(n, S1_KS, ALPHA_VARIANTS[variant])",
         "features.alpha_columns(n, S1_TREND_KS, ALPHA_VARIANTS[variant])"),
        ("features.change_columns(n, S1_KS)", "features.change_columns(n, S1_TREND_KS)"),
        ("[*features.FEATURES, *features.window_columns(n, S1_KS), *extra_cols(variant, n, combo),",
         "[*m1w.bundle_cols(S1_NAME_5B, n, False), *extra_cols(variant, n, combo),"),
        ("ks=S1_KS, recency=False", "ks=S1_KS, recency=S1_RECENCY"),
        ("ks=S1_KS, slope_ks=", "ks=S1_TREND_KS, slope_ks="),
        ('''s = json.loads(path.read_text())
    if s["selection"]["S1"] != S1_NAME_5B:
        sys.exit(f"5b S1 = {s['selection']['S1']}인데 이 스크립트는 S1 = {S1_NAME_5B}(창 k=3)로 짜여 있다. 멈춘다 (PLAN P9-D2 (2)).")''',
         "s = load_s1()"),
        ('"definition": "official 73 + window k=3 (7)"',
         '"definition": S1_NAME_5B, "window_ks": S1_KS, "trend_ks": S1_TREND_KS, "recency": S1_RECENCY'),
        ("evaluate.parallel(m1w.oof_task, tasks, train_jobs)",
         'runner.checkpointed("m1_trend_grid_" + variants[0], m1w.oof_task, tasks, train_jobs)'),
        ("evaluate.parallel(m1w.boot_task, btasks, args.jobs)",
         'runner.checkpointed("m1_trend_bootstrap", m1w.boot_task, btasks, args.jobs)'),
    ],
    "04g_m1_thought.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ("evaluate.parallel(m1w.boot_task, tasks, jobs)",
         'runner.checkpointed("m1_oof_bootstrap_" + base, m1w.boot_task, tasks, jobs)'),
        ("evaluate.parallel(oof_task, [((key, i), cfg, D[\"y\"], blocks, device) for i, cfg in enumerate(grid)], jobs)",
         '''runner.checkpointed("m1_thought_" + "_".join(map(str, key)), oof_task,
                               [((key, i), cfg, D["y"], blocks, device) for i, cfg in enumerate(grid)], jobs)'''),
    ],
    "04h_m1_cost_weight.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ("evaluate.parallel(oof_task, [((key, i), cfg, D[\"y\"], blocks, weights, device) for i, cfg in enumerate(grid)], jobs)",
         '''runner.checkpointed("m1_weights_" + "_".join(map(str, key)), oof_task,
                               [((key, i), cfg, D["y"], blocks, weights, device) for i, cfg in enumerate(grid)], jobs)'''),
    ],
    **{filename: [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ("evaluate.parallel(evaluate.boot_task, tasks_b + cap_tasks + ptasks, args.cpu_jobs)",
         f'runner.checkpointed("{name}_bootstrap", evaluate.boot_task, tasks_b + cap_tasks + ptasks, args.cpu_jobs)'),
    ] for filename, name in (("05_m2.py", "m2"), ("05b_m2_supplementary.py", "m2_supp"))},
    "06_m3.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ("evaluate.parallel(evaluate.boot_task, tasks_b + cap_tasks + ptasks, args.cpu_jobs)",
         'runner.checkpointed("m3_bootstrap", evaluate.boot_task, tasks_b + cap_tasks + ptasks, args.cpu_jobs)'),
        ('pi.write_text(json.dumps(io.round_floats(info), indent=1, default=str))',
         '''tmp = pi.with_suffix(".tmp")
        tmp.write_text(json.dumps(io.round_floats(info), indent=1, default=str))
        tmp.replace(pi)'''),
    ],
    "evaluate.py": [
        ("costs.write_parquet(COSTS_PATH)", 
         'tmp = COSTS_PATH.with_suffix(".tmp")\n    costs.write_parquet(tmp)\n    tmp.replace(COSTS_PATH)'),
    ],
    "sequences.py": [
        ('(directory / "meta.txt").write_text(f"{data.fingerprint}\\n{data.max_n}\\n")',
         'tmp = directory / "meta.tmp"\n    tmp.write_text(f"{data.fingerprint}\\n{data.max_n}\\n")\n    tmp.replace(directory / "meta.txt")'),
    ],
    "m3_text.py": [
        ('(directory / "meta.json").write_text(json.dumps(meta, indent=1))',
         '''tmp = directory / "meta.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(directory / "meta.json")'''),
    ],
    "07_m1_cross.py": [
        ("import argparse", "import argparse\nimport full_run_support as runner"),
        ("evaluate.parallel(refit_task, tasks, args.jobs)",
         'runner.checkpointed("m1_cross_refit", refit_task, tasks, runner.gpu_jobs())'),
        ("evaluate.parallel(evaluate.boot_task, btasks, args.jobs)",
         'runner.checkpointed("m1_cross_bootstrap", evaluate.boot_task, btasks, args.jobs)'),
    ],
}


def hardware():
    import numpy as np
    import torch
    import xgboost

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch could not find a CUDA GPU. Check the NVIDIA driver and CUDA visibility.")
    torch.ones((2, 2), device=DEVICE).square().sum().item()
    if not xgboost.build_info().get("USE_CUDA"):
        raise SystemExit("The installed XGBoost build lacks CUDA support.")
    x = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=np.float32)
    booster = xgboost.XGBClassifier(n_estimators=2, tree_method="hist", device=DEVICE).fit(x, np.array([0, 1, 0, 1]))
    actual = json.loads(booster.get_booster().save_config())["learner"]["generic_param"]["device"]
    if not actual.startswith("cuda"):
        raise SystemExit(f"XGBoost selected {actual} instead of CUDA.")
    gpu = torch.cuda.get_device_properties(0)
    gpu_id = str(gpu.uuid) if hasattr(gpu, "uuid") else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return {"name": gpu.name, "memory_bytes": gpu.total_memory, "gpu_id": gpu_id,
            "capability": list(torch.cuda.get_device_capability()), "torch_cuda": torch.version.cuda,
            "xgboost_device": actual}


def sources_at_root():
    return sorted([*ROOT.glob("code/[0-9]*.py"), *ROOT.glob("code/afp/*.py"), *ROOT.glob("code/tests/*.py"),
                   ROOT / "data/download.sh", ROOT / "pyproject.toml", ROOT / "uv.lock", ROOT / "full_run.sh"])


def run_stage(sandbox, name, command, required=(), *, before=None):
    done = sandbox / "state" / f"{name}.done"
    artifacts = [sandbox / path for path in required]
    if done.exists():
        missing = [str(p) for p in artifacts if not p.is_file() or p.stat().st_size == 0]
        if missing:
            raise RuntimeError(f"Completed stage {name} is missing artifacts: {missing}")
        print(f"[resume] {name}", flush=True)
        return
    if before is not None:
        before()
    print(f"\n== {name} ==", flush=True)
    log_path = sandbox / "logs" / f"{name}.log"
    with log_path.open("ab") as log:
        log.write(f"\n--- {name}: starting attempt ---\n".encode())
        log.flush()
        with subprocess.Popen(command, cwd=sandbox, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              start_new_session=True) as child:
            try:
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                status = child.wait()
            except KeyboardInterrupt:
                try:
                    os.killpg(child.pid, signal.SIGINT)
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    pass
                raise
    if status:
        raise SystemExit(f"{name} failed (exit {status}). See {log_path}. Rerun to resume.")
    if any(not p.is_file() or not p.stat().st_size for p in artifacts):
        raise RuntimeError(f"{name} exited successfully without writing all required output files")
    tmp = done.with_suffix(".tmp")
    tmp.write_text("complete\n")
    tmp.replace(done)


def stages(sandbox):
    cpu = os.environ["FULL_RUN_CPU_JOBS"]
    gpu = os.environ["FULL_RUN_GPU_JOBS"]
    py = ["uv", "run", "--no-sync", "python", "-u"]
    args_gpu = ["--device", DEVICE, "--gpu-jobs", gpu, "--jobs", cpu]
    args_dl = ["--device", DEVICE, "--cpu-jobs", cpu]
    args_jobs = ["--jobs", cpu]
    parsed = ["data/processed/trajectories.parquet", "data/processed/steps.parquet", "results/phase1/summary.json"]

    def clean_incomplete_parse():
        # 01_parse writes two files before its check. A retry starts with a clean isolated pair.
        for name in parsed:
            (sandbox / name).unlink(missing_ok=True)

    run_stage(sandbox, "00-download", ["bash", str(ROOT / "data/download.sh"), "swe-agent"],
              [f"data/swe-agent-trajectories/train-{i:05d}-of-00012.parquet" for i in range(12)])
    run_stage(sandbox, "01-parse", [*py, "code/01_parse.py"], parsed, before=clean_incomplete_parse)
    run_stage(sandbox, "02-split", [*py, "code/02_split.py", "--force"],
              ["data/processed/splits.parquet", "results/phase2/summary.json"])
    specs = [
        ("04-baselines", "03_baselines.py", ["--force", *args_jobs], "phase4/summary.json"),
        ("05-m1", "04_m1.py", ["--force", *args_jobs], "phase5/summary.json"),
        ("05-m1-solution-files", "04b_solution_files.py", [], "phase5/solution_files_summary.json"),
        ("05-m1-auroc", "04c_fig_auroc.py", [], "phase5/figures/auroc_by_n.png"),
        ("05-m1-supplementary", "04d_m1_supplementary.py", ["--final", *args_jobs], "phase5/supplementary/summary.json"),
        ("06-m2-dev", "05_m2.py", [*args_dl, "--jobs", gpu], "phase6/summary_dev.json"),
        ("06-m2-final", "05_m2.py", [*args_dl, "--final"], "phase6/summary.json"),
        ("06-m2-supplementary-dev", "05b_m2_supplementary.py", [*args_dl, "--jobs", gpu], None),
        ("06-m2-supplementary-final", "05b_m2_supplementary.py", [*args_dl, "--final"], "phase6/supplementary/summary.json"),
        ("07-m3-dev", "06_m3.py", args_dl, "phase7/summary_dev.json"),
        ("07-m3-final", "06_m3.py", [*args_dl, "--final"], "phase7/summary.json"),
        ("07-m3-fold-spread", "06b_m3_fold_spread.py", [], "phase7/fold_spread.csv"),
        ("08-cross-model", "07_m1_cross.py", args_jobs, "phase8/summary.json"),
        ("05b-m1-windows", "04e_m1_window.py", args_gpu, "phase5b/summary.json"),
        ("05c-m1-trends", "04f_m1_trend.py", args_gpu, "phase5c/summary.json"),
        ("05d-m1-thought", "04g_m1_thought.py", args_gpu, "phase5d/summary.json"),
        ("05e-m1-cost-weight", "04h_m1_cost_weight.py", args_gpu, "phase5e/summary.json"),
        ("05b-05e-m1-final", "full_run_driver.py", ["_variants"], "m1_variants/summary.json"),
    ]
    for name, script, args, required in specs:
        run_stage(sandbox, name, [*py, f"code/{script}", *args], [f"results/{required}"] if required else [])
        if name == "04-baselines":
            run_stage(sandbox, "04-tests", ["uv", "run", "--no-sync", "pytest"])


def read_json(path):
    return json.loads(path.read_text())


def frozen_variants():
    from afp import io
    import polars as pl

    m1w = importlib.import_module("04e_m1_window")
    m1t = importlib.import_module("04f_m1_trend")
    m1g = importlib.import_module("04g_m1_thought")
    m1h = importlib.import_module("04h_m1_cost_weight")
    upstream, handoff = m1h.upstream_check()
    summary = read_json(m1h.OUT_DIR / "summary.json")
    weights_handoff = read_json(m1h.DATA_DIR / "handoff.json")
    if not all(summary["criteria"].values()) or summary["status"] != "complete":
        raise ValueError("Phase 5e recorded incomplete criteria")
    if weights_handoff["summary"]["selection"] != summary["selection"]:
        raise ValueError("Phase 5e summary and handoff disagree")
    sources = [
        ("s1", m1w, upstream["phase5b_S1"], upstream["phase5b_S1"]),
        ("s2", m1t, upstream["phase5c_S2"], upstream["phase5c_S2"]),
        ("s3", m1g, upstream["phase5d_S3"], upstream["phase5d_S3"]),
        ("s4", m1h, summary["selection"]["S4_variant"], summary["selection"]["S4"]),
    ]
    variants = {}
    for tag, module, variant, bundle in sources:
        meta = read_json(module.OUT_DIR / "summary.json")
        if meta["device"] != DEVICE or not all(meta["criteria"].values()):
            raise ValueError(f"{tag}: incomplete upstream criteria or wrong device")
        grid = pl.read_csv(module.OUT_DIR / "grid.csv")
        for model, b1 in m1w.MODELS.items():
            variants[f"{model}_{tag}"] = {
                "tag": tag, "base_model": model, "use_b1": b1, "variant": variant, "bundle": bundle,
                "grid": grid.filter(pl.col("selected") & (pl.col("model") == model) & (pl.col("bundle") == variant)),
                "oof": pl.read_parquet(module.DATA_DIR / f"{model}__{variant}.parquet"),
            }
    return variants, upstream, handoff


def variant_refit(label, n, cfg, train_design, test_designs, train_lex, test_lex, weights, expected):
    import numpy as np
    import polars as pl

    from afp import split
    m1g = importlib.import_module("04g_m1_thought")
    m1h = importlib.import_module("04h_m1_cost_weight")
    scores = []
    for k, (fit, held, x_fit, x_held) in enumerate(m1g.fold_blocks(train_design, train_lex)):
        w = weights[k] if weights is not None else None
        fitted = m1h.fit_weighted(cfg, x_fit, train_design["y"][fit], w, DEVICE)
        reproduced = m1h.predict(fitted, x_held)
        if not np.array_equal(reproduced, expected[held]):
            raise ValueError(f"{label} N={n} fold={k}: frozen train OOF did not reproduce")
        test = test_designs[k]
        x_test = test["X"] if test_lex is None else np.column_stack((test["X"], test_lex[k]))
        scores.append(pl.DataFrame({"traj_id": test["traj_id"], "N": n, "fold": k, "p_fail": m1h.predict(fitted, x_test)}))
    if len(scores) != split.N_FOLDS:
        raise ValueError(f"{label} N={n}: incomplete test fold coverage")
    return label, n, pl.concat(scores)


def variant_final():
    import numpy as np
    import polars as pl

    import full_run_support as runner
    from afp import evaluate, features, io, metrics, preds, split, thought

    m1 = importlib.import_module("04_m1")
    m1w = importlib.import_module("04e_m1_window")
    m1t = importlib.import_module("04f_m1_trend")
    m1g = importlib.import_module("04g_m1_thought")
    m1h = importlib.import_module("04h_m1_cost_weight")
    m3 = importlib.import_module("06_m3")
    variants, upstream, handoff = frozen_variants()
    print("Frozen variant choices:", json.dumps({k: v["variant"] for k, v in variants.items()}), flush=True)

    out = io.RESULTS_DIR / "m1_variants"
    out.mkdir(parents=True, exist_ok=True)
    sets = evaluate.load_eval_sets()
    train, test = sets["train"], sets["test"]
    costs = evaluate.load_costs(sets)
    ks = range(split.N_FOLDS)
    k_curve = metrics.fixed_cap_curve(train, costs["train"], m1h.CAP_KS)
    k_star = metrics.select_cap(k_curve, metrics.SELECT_MAX_LOSS)["K"]
    if k_star != read_json(m1h.OUT_DIR / "summary.json")["k_star"]:
        raise ValueError("Fixed-cap selection differs from 5e")
    fold_k = {k: m1h.fold_k_star(train, k) for k in ks}
    scope = thought.TrainScope(train)
    train_b1 = preds.load_feature(m1.B1_MODEL, "train")
    test_b1 = [preds.load_feature(m1.B1_MODEL, "test", fold=k) for k in ks]
    feats_train, _ = m1t.build_features(train)
    feats_test, _ = m1t.build_features(test)
    s3 = upstream["phase5d_S3"]
    t_star, vocab_k = upstream["phase5d_t"], upstream["phase5d_vocab_k"]
    weight_basis = {
        m: m1h.lambda0(train, costs["train"], variants[f"{m}_s3"]["oof"], k_star)
        for m in m1w.MODELS
    } if any(v["tag"] == "s4" and v["bundle"] != "s3" for v in variants.values()) else {}

    def prefix_steps(trajs):
        return (io.scan_steps(["traj_id", "step_idx", "action_text"])
                .filter(pl.col("step_idx") <= max(evaluate.N_GRID))
                .join(trajs.select("traj_id").lazy(), on="traj_id", how="semi").collect())

    train_steps = prefix_steps(train) if "length" in s3 else None
    test_steps = prefix_steps(test) if s3 != "s2" else None
    by_model = {m: [] for m in variants}
    selected = []
    for n in evaluate.N_GRID:
        alive = metrics.running(train, n).sort("traj_id")
        test_ids = metrics.running(test, n).sort("traj_id")["traj_id"].to_list()
        train_lex, test_lex = None, None
        if "length" in s3:
            for split_feats, steps, trajectories in ((feats_train, train_steps, train), (feats_test, test_steps, test)):
                lengths = features.thought_length_features(steps, trajectories, n, m1g.KS)
                split_feats[n] = split_feats[n].join(lengths, on="traj_id", how="left")
        if "lexical" in s3:
            train_lex = m1h.load_lexical(train, train, n, t_star, vocab_k)
            corpus = thought.Corpus.build(test_steps, test, n)
            test_lex = {}
            for k in ks:
                vocabulary = sorted((r for r in handoff["vocabulary"] if r["N"] == n and r["fold"] == k),
                                    key=lambda r: r["rank"])
                if len(vocabulary) != vocab_k or any(r["padded"] for r in vocabulary):
                    raise ValueError(f"N={n} fold={k}: incomplete stored fit vocabulary")
                test_lex[k] = corpus.transform(test_ids, vocabulary, vocab_k, m1g.KS)
            del corpus
        tasks = []
        for label, v in variants.items():
            tag, use_b1 = v["tag"], v["use_b1"]
            row, = v["grid"].filter(pl.col("N") == n).iter_rows(named=True)
            cfg = json.loads(row["config"])
            if tag == "s1":
                cols = m1w.bundle_cols(v["variant"], n, use_b1)
            elif tag == "s2":
                cols = m1t.bundle_cols(v["variant"], n, use_b1, m1g.S2[1])
            else:
                cols = m1g.columns("length" if "length" in s3 else "s2", n, use_b1)
            has_lex = tag in ("s3", "s4") and train_lex is not None
            d_train = m1w.design(train, feats_train, train_b1 if use_b1 else None, n, cols)
            d_test = [m1w.design(test, feats_test, test_b1[k] if use_b1 else None, n, cols) for k in ks]
            reference = v["oof"].filter(pl.col("N") == n).sort("traj_id")
            if (d_train["traj_id"].to_list() != reference["traj_id"].to_list()
                    or any(d["traj_id"].to_list() != test_ids for d in d_test)
                    or d_train["traj_id"].to_list() != alive["traj_id"].to_list()):
                raise ValueError(f"{label} N={n}: prediction rows differ from the frozen fit")
            weights, lam = None, None
            if tag == "s4" and v["bundle"] != "s3":
                kind = v["bundle"]
                suffix = v["variant"].removeprefix(kind + "_")
                lam0 = weight_basis[v["base_model"]][m1h.LAMBDA0_KIND[kind]][0]
                lam = m1h.lambda_value(suffix, lam0)
                if not math.isclose(lam, float(row["lambda"]), rel_tol=0, abs_tol=5.1e-7):
                    raise ValueError(f"{label} N={n}: reconstructed lambda differs from the selected row")
                weights = [m1h.fit_weights(alive.filter(pl.col("fold") != k), scope, k, n, kind, lam, fold_k[k], costs["train"])
                           for k in ks]
            tasks.append((label, n, cfg, d_train, d_test, train_lex if has_lex else None,
                          test_lex if has_lex else None, weights, reference["p_fail"].to_numpy()))
            selected.append({"model": label, "base_model": v["base_model"], "N": n, "stage": tag.upper(),
                             "bundle": v["bundle"], "variant": v["variant"], "lambda": lam,
                             "n_features": len(cols) + (train_lex[0].shape[1] if has_lex else 0), "config": row["config"]})
        for label, _, fold_scores in runner.checkpointed(f"m1_variants_refit_N{n}", variant_refit, tasks, runner.gpu_jobs()):
            by_model[label].append(fold_scores)

    scored = {}
    for label, v in variants.items():
        folds = preds.normalize_folds(pl.concat(by_model[label]))
        five = folds.sort("N", "traj_id", "fold")
        mean = five.filter(pl.col("fold") == 0).select("traj_id", "N").with_columns(
            p_fail=pl.Series(five["p_fail"].to_numpy().reshape(-1, split.N_FOLDS).mean(axis=1)))
        all_scores = preds.normalize(pl.concat([v["oof"], mean]))
        config = {"phase": v["tag"], "selected": [r for r in selected if r["model"] == label],
                  "device": DEVICE, "test_input": "fold-matched B1 and train-fold vocabulary when applicable"}
        preds.write(label, all_scores, sets, evaluate.N_GRID, config, "5fold-oof/test-fold-mean", force=True)
        preds.write_test_folds(label, folds, test, evaluate.N_GRID, split.N_FOLDS, force=True)
        scored[label] = (all_scores, folds)

    official = {m: (preds.read(m), preds.read_test_folds(m)) for m in m1w.MODELS}
    all_models = {**scored, **official}
    main, _, chosen = evaluate.operating_points(all_models, sets, costs, k_star)
    cap, _ = evaluate.cap_rows(sets, costs, k_star, k_curve)
    disc = pl.concat([evaluate.discrimination_table(label, p, sets, evaluate.N_GRID) for label, (p, _) in scored.items()])
    tasks, keys = evaluate.bootstrap_tasks(scored, sets, costs, chosen, k_star, dict.fromkeys(scored, evaluate.N_GRID), evaluate.N_BOOT)
    cap_tasks, cap_keys = evaluate.cap_bootstrap_tasks(sets, costs, k_star, evaluate.N_BOOT)
    pairs = [(label, v["base_model"]) for label, v in variants.items()] + [(f"{m}_s4", f"{m}_s3") for m in official]
    pair_tasks, pair_keys = m3.paired_tasks(pairs, all_models, sets, costs, chosen, evaluate.N_BOOT)
    jobs = int(os.environ["FULL_RUN_CPU_JOBS"])
    boots = dict(zip(keys + cap_keys, runner.checkpointed("m1_variants_bootstrap", evaluate.boot_task, tasks + cap_tasks, jobs)))
    paired = runner.checkpointed("m1_variants_pairs", evaluate.boot_task, pair_tasks, jobs)
    pairing = pl.concat([frame.with_columns(a=pl.lit(a), b=pl.lit(b), N=pl.lit(n))
                         for (a, b, n), frame in zip(pair_keys, paired)]).select("a", "b", "N", "stat", "estimate", "lo", "hi", "n_boot")
    ops = evaluate.operating_table(cap + [r for r in main if r["model"] in scored], boots)
    test_rows = ops.filter((pl.col("split") == "test") & (pl.col("model") != "b0_cap"))
    if test_rows.height != len(variants) * len(evaluate.N_GRID) * len(evaluate.POLICIES) or test_rows["d_saved_tokens_lo"].null_count():
        raise ValueError("Final M1 variant operating points or token intervals are incomplete")
    plots_curves = out / "cost_curves"
    plots_curves.mkdir(exist_ok=True)
    for label, (p, folds) in scored.items():
        for (name, n), curve in evaluate.model_curves(p, sets, costs, evaluate.N_GRID, fold_preds=folds).items():
            evaluate.thin_curve(curve).write_csv(plots_curves / f"{label}_{name}_N{n}.csv", float_precision=10)
    for filename, frame in {
        "discrimination": disc, "discrimination_ci": evaluate.discrimination_ci(boots), "operating_points": ops,
        "n_summary": evaluate.n_summary(ops), "paired": pairing, "selected_configurations": pl.DataFrame(selected),
    }.items():
        frame.write_csv(out / f"{filename}.csv", float_precision=10)
    io.write_summary(out / "summary.json", {
        "status": "complete", "seed": io.SEED, "device": DEVICE, "k_star": k_star, "k_proposal": evaluate.K_PROPOSAL,
        "n_boot": evaluate.N_BOOT, "select_max_loss": metrics.SELECT_MAX_LOSS, "judge_max_loss": metrics.JUDGE_MAX_LOSS,
        "selection": {label: {**{k: v[k] for k in ("tag", "bundle", "variant", "base_model")},
                              **({"trend_combo": list(m1g.S2[1])} if v["tag"] == "s2" else {}),
                              **({"vocabulary_min_count": t_star, "vocabulary_size": vocab_k}
                                 if v["tag"] in ("s3", "s4") and "lexical" in s3 else {})}
                      for label, v in variants.items()},
        "train_oof_refit_exact": True, "paired_comparisons": pairs,
    })


# The display groups leave 8B/405B transfer results and train-only ablations on their own scales.
GROUPS = {
    "baselines": ("Baselines and reference oracle", ["b0_err", "b0_editfail", "b1_static", "b1_n", "ref_oracle_loo"]),
    "m1": ("M1 · official", ["m1_lr", "m1_lr_b1", "m1_xgb", "m1_xgb_b1"]),
    "m1_variants": ("M1 · selected S1–S4 chain", [f"{m}_s{i}" for m in ("m1_xgb", "m1_xgb_b1") for i in range(1, 5)]),
    "m1_wide": ("M1 · supplementary grid", ["m1w_xgb", "m1w_xgb_b1"]),
    "m2": ("M2 · sequence models", ["m2_lstm", "m2_lstm_b1", "m2x_nocum", "m2x_nocum_b1"]),
    "m3": ("M3 · text and fusion", ["m3_bert", "m3_bert_b1"]),
}
SOURCES = {
    "phase4": "baselines", "phase5": "m1", "phase5/supplementary": "m1_supplementary",
    "phase6": "m2", "phase6/supplementary": "m2_supplementary", "phase7": "m3",
    "m1_variants": "m1_variants",
}
DISPLAY = {
    "b0_err": "B0 errors", "b0_editfail": "B0 failed edits",
    "b1_static": "B1 static", "b1_n": "B1 by N", "ref_oracle_loo": "LOO oracle (reference)",
    "m1_lr": "M1 logistic", "m1_lr_b1": "M1 logistic + B1", "m1_xgb": "M1 XGBoost", "m1_xgb_b1": "M1 XGBoost + B1",
    "m1w_xgb": "M1 wide grid", "m1w_xgb_b1": "M1 wide grid + B1",
    "m2_lstm": "M2 LSTM", "m2_lstm_b1": "M2 LSTM + B1", "m2x_nocum": "M2 no cumulative",
    "m2x_nocum_b1": "M2 no cumulative + B1", "m3_bert": "M3 ModernBERT", "m3_bert_b1": "M3 ModernBERT + B1",
    **{f"m1_xgb{'_b1' if b1 else ''}_s{i}": f"M1 S{i}{' + B1' if b1 else ''}" for b1 in (False, True) for i in range(1, 5)},
}
DISC = {"auroc": "AUROC", "pr_auc": "PR-AUC", "within_pair": "Within-issue AUROC (pair-weighted)"}
OPS = {"lost_success_hi": "Successful runs lost, 95% upper bound",
       "saved_steps": "Steps saved", "saved_tokens": "Context tokens saved",
       "d_saved_tokens": "Token savings above K* (percentage points)"}


def data_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    return value


def consolidated(raw, out):
    import polars as pl
    from afp import evaluate, io

    disc, operating = [], []
    for source, label in SOURCES.items():
        base = raw / source
        d = pl.read_csv(base / "discrimination.csv", schema_overrides={"N": pl.Int64})
        ci = pl.read_csv(base / "discrimination_ci.csv")
        for metric in (*DISC, "within_issue_mean"):
            limits = (ci.filter(pl.col("stat") == metric)
                      .select("model", "split", "N", pl.col("lo").alias(metric + "_lo"), pl.col("hi").alias(metric + "_hi")))
            d = d.join(limits, on=["model", "split", "N"], how="left")
        d = d.with_columns(source=pl.lit(label))
        disc.append(d)
        o = pl.read_csv(base / "operating_points.csv", schema_overrides={"N": pl.Int64, "tau": pl.Float64, "cap": pl.Int64})
        if source != "phase4":
            o = o.filter(pl.col("model") != "b0_cap")
        operating.append(o.with_columns(source=pl.lit(label)))
    discrimination = pl.concat(disc, how="diagonal_relaxed").sort("model", "split", "N")
    ops = pl.concat(operating, how="diagonal_relaxed").sort("model", "policy", "split", "N")
    if discrimination.select("model", "split", "N").is_duplicated().any():
        raise ValueError("Duplicate 70B discrimination rows")
    if ops.select("model", "split", "policy", "N").is_duplicated().any():
        raise ValueError("Duplicate 70B operating points")
    if set(discrimination["model"].unique()) != set(DISPLAY):
        raise ValueError(f"Unexpected 70B model coverage: {discrimination['model'].unique().to_list()}")
    test_ops = ops.filter((pl.col("split") == "test") & (pl.col("model") != "b0_cap"))
    for c in ("saved_steps", "saved_tokens", "d_saved_tokens_lo", "d_saved_tokens_hi"):
        if test_ops[c].null_count():
            raise ValueError(f"Missing {c} in 70B test operating points")
    n_summary = evaluate.n_summary(ops)
    out.mkdir()
    for name, table in {"discrimination": discrimination, "operating_points": ops, "n_summary": n_summary}.items():
        table.write_csv(out / f"{name}.csv", float_precision=10)
        io.write_summary(out / f"{name}.json", finite_json(table.to_dicts()))
    return discrimination.to_dicts(), ops.to_dicts()


def plot_reports(raw, output, discrimination, ops, k_star, k_proposal, judge):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    from afp.evaluate import N_GRID

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22, "figure.dpi": 140})
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6F4E7C", "#A26629", "#4798B5", "#545454", "#3F5B30", "#551B01"]
    styles = ["-", "--", "-.", ":", "-", "--", "-.", ":", "-", "--"]
    ns = sorted({r["N"] for r in discrimination if r["model"] != "b0_cap"})
    test_caps = {r["policy"]: r for r in ops if r["split"] == "test" and r["model"] == "b0_cap"}
    cap_styles = {"cap": ("#343434", "--", f"K* = {k_star}"), "cap_proposal": ("#7C7C7C", ":", f"Proposal K = {k_proposal}")}

    def save(fig, folder, name):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{name}.png", bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)

    def series(ax, rows, model, metric, index, *, intervals=False):
        selected = sorted((r for r in rows if r["model"] == model and r["N"] is not None and r.get(metric) is not None
                           and math.isfinite(r[metric])), key=lambda r: r["N"])
        if not selected:
            return False
        color = colors[index % len(colors)]
        x = [r["N"] for r in selected]
        ys = [r[metric] for r in selected]
        factor = 100 if metric == "d_saved_tokens" else 1
        ax.plot(x, [factor * y for y in ys], styles[index % len(styles)], marker="o",
                markersize=3, linewidth=1.45, color=color, label=DISPLAY.get(model, model))
        if intervals:
            bounds = [(r["N"], r[metric + "_lo"] * factor, r[metric + "_hi"] * factor)
                      for r in selected if r.get(metric + "_lo") is not None and r.get(metric + "_hi") is not None]
            if bounds:
                bx, low, high = zip(*bounds)
                ax.vlines(bx, low, high, color=color, alpha=0.35, linewidth=1.2)
        return True

    def reference(ax, metric):
        if metric == "lost_success_hi":
            ax.axhline(judge, color="#9D2027", linestyle="--", linewidth=1)
        for policy, cap in test_caps.items():
            value = 0.0 if metric == "d_saved_tokens" and policy == "cap" else cap.get(metric)
            if value is not None:
                color, style, _ = cap_styles[policy]
                ax.axhline(value * (100 if metric == "d_saved_tokens" else 1), color=color, linestyle=style, linewidth=0.9)
        if metric != "d_saved_tokens":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    def handles(metrics):
        if not set(metrics) & set(OPS):
            return []
        return [Line2D([], [], color=color, linestyle=style, label=label) for color, style, label in cap_styles.values()] + [
            Line2D([], [], color="#9D2027", linestyle="--", label=f"Loss upper-bound limit ({judge:.0%})")]

    def draw(rows, groups, metrics, heading, folder, name, *, intervals=False):
        ng, nm = len(groups), len(metrics)
        if ng == 1:
            nrow, ncol = (1, nm) if nm <= 3 else (2, 2)
            figsize = (5.2 * ncol, 3.45 * nrow + 0.8)
        else:
            nrow, ncol = ng, nm
            figsize = (4.15 * ncol, 2.55 * nrow + 1.1)
        fig, axs = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False, layout="constrained")
        fig.suptitle(heading, x=0.05, ha="left", weight="bold", fontsize=15)
        for gi, (group_label, models) in enumerate(groups):
            for mi, (metric, metric_label) in enumerate(metrics.items()):
                ax = axs.flat[mi] if ng == 1 else axs[gi, mi]
                subplot = metric_label if ng == 1 else (f"{group_label}\n{metric_label}" if mi == 0 else metric_label)
                ax.set_title(subplot, loc="left", fontsize=9.5, weight="bold")
                line = False
                for index, model in enumerate(models):
                    line |= series(ax, rows, model, metric, index, intervals=intervals)
                if metric in OPS:
                    reference(ax, metric)
                if not line:
                    ax.text(0.5, 0.5, "No values for these models", transform=ax.transAxes, ha="center", color="#666666")
                ax.set_xticks(ns)
                if ng == 1 or gi == ng - 1:
                    ax.set_xlabel("Prefix length N (steps)")
                if mi == nm - 1:
                    group_axes = list(axs.flat) if ng == 1 else axs[gi]
                    legend_items = {}
                    for other in group_axes:
                        items, labels = other.get_legend_handles_labels()
                        legend_items.update(zip(labels, items))
                    items = [legend_items[DISPLAY.get(model, model)] for model in models if DISPLAY.get(model, model) in legend_items]
                    guide = handles(metrics) if ng == 1 or gi == 0 else []
                    if items or guide:
                        ax.legend(handles=items + guide, fontsize=7.7, loc="upper left", bbox_to_anchor=(1.0, 1.02),
                                  frameon=False)
        for ax in list(axs.flat)[ng * nm:]:
            ax.set_visible(False)
        if ng > 1:
            for mi in range(nm):
                lower, upper = zip(*(axs[gi, mi].get_ylim() for gi in range(ng)))
                for gi in range(ng):
                    axs[gi, mi].set_ylim(min(lower), max(upper))
        save(fig, folder, name)

    all_groups = list(GROUPS.values())
    for split_name, split_label in (("test", "70B held-out test"), ("train_oof", "70B train OOF")):
        rows = [r for r in discrimination if r["split"] == split_name]
        draw(rows, all_groups, DISC, f"All models · {split_label} discrimination", output / "all_models",
             f"discrimination_{split_name}")
    for policy in ("combined", "single"):
        point_rows = [r for r in ops if r["split"] == "test" and r["policy"] == policy]
        draw(point_rows, all_groups, OPS, f"All models · 70B test · {policy} policy", output / "all_models",
             f"operating_points_{policy}")

    base_xgb = ["m1_xgb", "m1_xgb_b1"]
    families = {
        "baselines": GROUPS["baselines"][1],
        "m1": GROUPS["m1"][1],
        "m1_variants": base_xgb + GROUPS["m1_variants"][1],
        "m1_supplementary": base_xgb + GROUPS["m1_wide"][1],
        "m2": GROUPS["m2"][1],
        "m3": GROUPS["m3"][1],
    }
    display_titles = {"baselines": "Baselines", "m1": "M1 official", "m1_variants": "M1 official → S1 → S2 → S3 → S4",
                      "m1_supplementary": "M1 official vs wider grid and extended N", "m2": "M2 cumulative and no-cumulative variants",
                      "m3": "M3 ModernBERT and B1 fusion"}
    test_disc = [r for r in discrimination if r["split"] == "test"]
    combined = [r for r in ops if r["split"] == "test" and r["policy"] == "combined"]
    for family, models in families.items():
        groups = [(display_titles[family], models)]
        draw(test_disc, groups, DISC, display_titles[family] + " · 70B test", output / family, "discrimination", intervals=True)
        draw(combined, groups, OPS, display_titles[family] + " · 70B test combined policy", output / family, "operating_points",
             intervals=True)

    caps = [r for r in data_rows(raw / "phase4/fixed_cap.csv") if r["split"] == "test"]
    curves = {m: raw / source / "cost_curves" for source, models in (("phase4", GROUPS["baselines"][1][:-1]),
              ("phase5", GROUPS["m1"][1]), ("phase6", GROUPS["m2"][1][:2]), ("phase6/supplementary", GROUPS["m2"][1][2:]),
              ("phase7", GROUPS["m3"][1]), ("m1_variants", GROUPS["m1_variants"][1])) for m in models}
    curves_out = output / "cost_curves"
    modeled_prefixes = {(r["model"], r["N"]) for r in test_disc}
    for n in N_GRID:
        plot_groups = [("Baselines and official models", ["b0_err", "b1_n", "m1_xgb", "m1_xgb_b1", "m2_lstm", "m3_bert"]),
                       ("M1 feature and weighting chain", ["m1_xgb", *[f"m1_xgb_s{i}" for i in range(1, 5)]])]
        fig, axs = plt.subplots(2, 2, figsize=(12.5, 7), layout="constrained")
        fig.suptitle(f"70B test cost curves · N = {n}", x=0.05, ha="left", weight="bold", fontsize=15)
        for row, (title, models) in enumerate(plot_groups):
            for col, (metric, ylabel) in enumerate((("saved_steps", "Steps saved"), ("saved_tokens", "Context tokens saved"))):
                ax = axs[row, col]
                ax.set_title(title + " · " + ylabel, loc="left", fontsize=10, weight="bold")
                ax.plot([float(r["lost_success"]) for r in caps], [float(r[metric]) for r in caps], color="#282828",
                        linestyle="--", label="Fixed cap K sweep")
                for policy, kval in (("cap", k_star), ("cap_proposal", k_proposal)):
                    pt, = [r for r in caps if int(r["K"]) == kval]
                    ax.scatter(float(pt["lost_success"]), float(pt[metric]), color=cap_styles[policy][0], s=24, zorder=5,
                               marker="D" if policy == "cap" else "s", label=cap_styles[policy][2])
                for i, model in enumerate(models):
                    if (model, n) not in modeled_prefixes:
                        continue
                    points = data_rows(curves[model] / f"{model}_test_N{n}.csv")
                    ax.plot([float(r["lost_success"]) for r in points], [float(r[metric]) for r in points],
                            color=colors[i], linestyle=styles[i], label=DISPLAY[model])
                ax.set_xlim(0, 0.10)
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.set_xlabel("Successful runs lost")
                if col == 1:
                    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.02), frameon=False)
        save(fig, curves_out, f"test_N{n}")

    cross = raw / "phase8"
    cross_disc = data_rows(cross / "discrimination.csv")
    cross_ops = data_rows(cross / "operating_points.csv")
    groups = sorted({r["split"] for r in cross_disc})
    fig, axs = plt.subplots(len(groups), 3, figsize=(12.5, 2.5 * len(groups) + 0.6), squeeze=False, layout="constrained")
    fig.suptitle("M1 transfer across trajectory populations", x=0.05, ha="left", weight="bold", fontsize=15)
    for i, group in enumerate(groups):
        for j, (metric, label) in enumerate((("auroc", "AUROC"), ("saved_steps", "Steps saved"), ("saved_tokens", "Context tokens saved"))):
            ax = axs[i, j]
            ax.set_title(f"{group} · {label}", loc="left", fontsize=9, weight="bold")
            table = cross_disc if metric == "auroc" else [r for r in cross_ops if r["policy"] == "combined"]
            for k, model in enumerate(("m1_lr", "m1_xgb")):
                pts = sorted((int(r["N"]), float(r[metric])) for r in table if r["split"] == group and r["model"] == model and r[metric])
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, styles[k], color=colors[k], marker="o", markersize=3, label=DISPLAY[model])
            if metric != "auroc":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                for policy, (color, style, title) in cap_styles.items():
                    baseline, = [r for r in cross_ops if r["split"] == group and r["policy"] == policy]
                    ax.axhline(float(baseline[metric]), color=color, linestyle=style, label=title)
            ax.set_xticks([n for n in ns if n in (3, 5, 8, 10, 15, 20)])
            if i == len(groups) - 1:
                ax.set_xlabel("Prefix length N (steps)")
            if j == 2 and i == 0:
                ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.02), frameon=False)
    save(fig, output / "cross_model", "transfer_combined")


def publish(sandbox, provenance):
    raw = sandbox / "results"
    staging = sandbox / "publication"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    from afp import evaluate, io, metrics

    baseline = read_json(raw / "phase4/summary.json")
    k_star = baseline["k_star"]
    discrimination, ops = consolidated(raw, staging / "tables")
    plot_reports(raw, staging / "plots", discrimination, ops, k_star, evaluate.K_PROPOSAL, metrics.JUDGE_MAX_LOSS)
    shutil.copytree(raw, staging / "phases")
    shutil.copytree(sandbox / "logs", staging / "logs")
    for folder in ("tables", "plots", "phases"):
        if not any((staging / folder).iterdir()):
            raise RuntimeError(f"Empty publication directory {folder}")
    report = """# Full experiment results

- `tables/` contains unified 70B discrimination, operating points, and all-prefix summaries in CSV and JSON.
- `plots/` contains all-model, model-family, cost-curve, and cross-model transfer figures.
- `phases/` contains original per-phase reports and their train-only candidate tables, SHAP figures, and paired comparisons.
- `phases/m1_variants/` contains the final evaluation for the selected S1–S4 chain and the comparisons paired against official M1.
- `logs/` contains stage output. `manifest.json` records the run fingerprint, protocol, devices, and working paths.

The 70B training rows use out-of-fold predictions. Test discrimination uses fold-mean scores. Test operating points apply the train-selected policy separately to each fold-model score and average the results. The transfer experiment uses the separate populations named in its tables.

Steps and context-token savings are fractions in the tables. Differences are relative to the train-selected fixed cap K*. The proposal cap is also shown. Both fixed caps appear in the cost curves. Shown intervals are 95% issue-bootstrap intervals where available. A blank CSV field or null JSON value represents an unavailable or non-finite entry. An infinite threshold in CSV means the score does not trigger early stopping.

S1–S4 test figures use the bundles selected by this run's train OOF stages. Unselected S1–S4 candidates and the other development ablations appear in their phase's OOF tables.
"""
    (staging / "README.md").write_text(report)
    counts = {name: sum(p.is_file() for p in (staging / name).rglob("*")) for name in ("tables", "plots", "phases", "logs")}
    io.write_summary(staging / "manifest.json", {
        **provenance, "status": "complete", "file_counts": counts, "seed": io.SEED,
        "n_boot": evaluate.N_BOOT, "K_star": k_star, "K_proposal": evaluate.K_PROPOSAL,
        "train_selection_max_loss": metrics.SELECT_MAX_LOSS, "test_judgment_max_loss": metrics.JUDGE_MAX_LOSS,
        "m1_chain": read_json(raw / "m1_variants/summary.json")["selection"],
        "execution": {"xgboost_training": "CUDA hist", "xgboost_prediction_and_tree_shap": "CPU on recorded trees",
                      "torch_training_and_scoring": "CUDA", "sklearn_and_resampling": "CPU"},
        "working_directory": str(sandbox.relative_to(ROOT)),
        "prediction_directory": str((sandbox / "data/processed/preds").relative_to(ROOT)),
    })
    if FINAL.exists():
        raise FileExistsError(f"{FINAL} already exists")
    FINAL.parent.mkdir(exist_ok=True)
    staging.rename(FINAL)


def positive_env(name, default):
    value = os.environ.get(name) or str(default)
    if not value.isdecimal() or int(value) <= 0:
        raise SystemExit(f"{name} must be a positive integer")
    os.environ[name] = value


def main(check):
    positive_env("FULL_RUN_CPU_JOBS", min(16, len(os.sched_getaffinity(0))))
    positive_env("FULL_RUN_GPU_JOBS", 4)
    # Don't let a sourced PYTHONPATH select modules from the checkout over the copy.
    os.environ.pop("PYTHONPATH", None)
    hw = json.loads(subprocess.check_output([sys.executable, str(Path(__file__)), "_cuda_info"], text=True))
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "xgboost", "scikit-learn", "polars", "numpy", "pyarrow", "transformers", "shap", "matplotlib", "joblib")}
    sources = sources_at_root()
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    identity = {"gpu": hw, "versions": versions, "python": sys.version, "sources": hashes}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    sandbox = WORK / key
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    provenance = {"run_id": key, "commit": commit, **identity}
    if FINAL.exists() and not check:
        manifest = FINAL / "manifest.json"
        if manifest.is_file():
            recorded = read_json(manifest)
            if recorded.get("run_id") == key and recorded.get("status") == "complete":
                intact = all(sum(p.is_file() for p in (FINAL / folder).rglob("*")) == n
                             for folder, n in recorded["file_counts"].items())
                if intact:
                    print(f"Already complete: {FINAL}")
                    return
                raise SystemExit(f"{FINAL} is incomplete. Move it aside and rerun to republish from the checkpoints.")
        raise SystemExit(f"{FINAL} already contains a different run. Move it aside before publishing this run.")
    for folder in ("state", "logs"):
        (sandbox / folder).mkdir(parents=True, exist_ok=True)
    stage_sources(sandbox, sources)
    for script in (sandbox / "code").rglob("*.py"):
        compile(script.read_bytes(), str(script), "exec")
    print(f"Run {key} · {hw['name']} · CUDA {hw['torch_cuda']}")
    print(f"CPU jobs: {os.environ['FULL_RUN_CPU_JOBS']} · GPU jobs: {os.environ['FULL_RUN_GPU_JOBS']}")
    print(f"Logs and checkpoints: {sandbox}")
    if check:
        print("Preflight complete. No experiment stages were launched.")
        return
    stages(sandbox)
    sys.path.insert(0, str(sandbox / "code"))
    print("\n== publishing final tables and plots ==", flush=True)
    publish(sandbox, provenance)
    print(f"Complete: {FINAL}")


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["_cuda_info"]:
            print(json.dumps(hardware()))
        elif sys.argv[1:] == ["_variants"]:
            variant_final()
        else:
            main(sys.argv[1:] == ["--check"])
    except KeyboardInterrupt:
        print("\nInterrupted. Run bash full_run.sh again to resume.", file=sys.stderr)
        raise SystemExit(130) from None
PYTHON
mv -f -- "$launcher.tmp" "$launcher"
exec uv run --no-sync python "$launcher" "$@"
