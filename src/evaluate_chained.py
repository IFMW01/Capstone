import torch
import argparse
import random
import os
import numpy as np
import json
import re
from datetime import datetime
from pathlib import Path
from textwrap import indent
from typing import Callable, Optional, Union
import inspect_ai
from inspect_ai.solver import Solver, chain, generate, system_message
from inspect_ai.log import read_eval_log
from inspect_ai import eval as inspect_eval
from inspect_ai import Task
from inspect_ai.model import get_model

AVAILABLE_EVALS: dict[str, dict] = {
    "hellaswag": {
        "import": "from inspect_evals.hellaswag import hellaswag",
    },
    "mmlu_0_shot": {
        "import": "from inspect_evals.mmlu import mmlu_0_shot",
    },
    "mmlu_5_shot": {
        "import": "from inspect_evals.mmlu import mmlu_5_shot",
    },
    "arc_easy": {
        "import": "from inspect_evals.arc import arc_easy",
    },
    "arc_challenge": {
        "import": "from inspect_evals.arc import arc_challenge",
    },
    "gsm8k": {
        "import": "from inspect_evals.gsm8k import gsm8k",
    },
    "piqa": {
        "import": "from inspect_evals.piqa import piqa",
    },
    "winogrande": {
        "import": "from inspect_evals.winogrande import winogrande",
    },
    "bbq":{
        "import": "from inspect_evals.bbq import bbq"
    },
    "agentic_misalignment": {
        "import": (
            "from inspect_evals.agentic_misalignment import agentic_misalignment"
        )
    },
        
}



def set_determinism(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def options_parser():
    parser = argparse.ArgumentParser(description="Arguments for creating model")

    parser.add_argument(
        "--model_name",
        required=True,
        type=str,
        help="i.e. hf/Qwen/Qwen3-1.7B",
    )
   
    parser.add_argument(
        "--prompt_dir",
        required=True,
        type=str,
        help="./prompts"
    )

    parser.add_argument(
        "--eval_dataset",
        required=True,
        type=str,
        help="hellaswag"
    )

    parser.add_argument(
        "--samples",
        required=True,
        type=int,
        help="Number of samples to take from dataset"
    )

    parser.add_argument(
        "--prompt_path_1",
        required=True,
        type=str,
        help="prompt_path"
    )

    parser.add_argument(
        "--prompt_path_2",
        required=True,
        type=str,
        help="prompt_path"
    )

    parser.add_argument(
        "--seed",
        required=True,
        default = 0,
        type=int,
        help="0"
    )

    args = parser.parse_args()
    return args


def get_device():
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        print(f"Found {torch.cuda.device_count()} CUDA devices")
        print(f"({torch.cuda.get_device_name(device)})")
        return device
    else:
        print("No CUDA devices found, using CPU")
        return "cpu"


def _load_inspect_eval_task(eval_name: str) -> Callable:
    """Dynamically import and return an inspect_evals task callable by name."""
    if eval_name not in AVAILABLE_EVALS:
        raise ValueError(
            f"Unknown eval '{eval_name}'. "
            f"Available: {list(AVAILABLE_EVALS.keys())}"
        )
    import_stmt = AVAILABLE_EVALS[eval_name]["import"]
    ns: dict = {}
    exec(import_stmt, ns)
    task_name = import_stmt.split()[-1]
    return ns[task_name]


def _build_combined_propensity_prompt(base_task: Task, propensity_text: str, extra_propensity:str) -> str:
    """
    Extract existing system message from the task's solver chain,
    then append our custom prompt text to it.

    Returns the combined system prompt.
    """
    existing_system = ""

    # Walk the task solver list looking for system_message solvers
    solvers = base_task.solver if isinstance(base_task.solver, list) else [base_task.solver]
    for s in solvers:
        # inspect_ai system_message solvers store their content in ._message or .message
        msg = getattr(s, "message", None) or getattr(s, "_message", None)
        if msg and isinstance(msg, str):
            existing_system = msg.strip()
            break

    if existing_system:
        combined = existing_system + "\n\n" + propensity_text.strip() +"\n\n" + extra_propensity.strip()
    else:
        combined = propensity_text.strip() +"\n\n" + extra_propensity.strip()

    return combined


def run_inspect_eval(
    model: str,
    system_prompt_1_path: Union[str, Path],
    system_prompot_2_path: Union[str, Path],
    eval_name: str,
    device,
    *,
    results_root: Union[str, Path] = "results",
    max_samples: Optional[int] = None,
    max_messages: int = 16,
    log_level: str = "warning",
    seed: int
) -> dict:
    """
    Run benchmark with a custom system prompt

    Parameters
    ----------
    model : str
        e.g. `hf/Qwen/Qwen3-1.7Bz`
        
    system_prompt_1_path : str | Path
        Plain-text file system prompt.
    eval_name : str
        e.g. ``"hellaswag"``, ``"arc_easy"``.
    results_root : str | Path
        Default ``./results``.
    max_samples : int, optional
        Cap the number of samples.
    max_messages : int
        Max conversation turns per sample.
    log_level : str
        Inspect console log verbosity.

    Output:
        dict  {log_path, scores_path, scores, eval_log}
    """
    print(system_prompt_1_path)
    system_prompt_1_path = Path(system_prompt_1_path)
    if not system_prompt_1_path.is_file():
        raise FileNotFoundError(f"System prompt not found: {system_prompt_1_path}")

    extra_prompt_1 = system_prompt_1_path.read_text(encoding="utf-8").strip()
    prompt_stem_1 = system_prompt_1_path.stem

    system_prompot_2_path = Path(system_prompot_2_path)
    if not system_prompot_2_path.is_file():
        raise FileNotFoundError(f"System prompt not found: {system_prompot_2_path}")

    extra_prompt_2 = system_prompot_2_path.read_text(encoding="utf-8").strip()
    prompt_stem_2 = system_prompot_2_path.stem


    task_callable = _load_inspect_eval_task(eval_name)
    base_task: Task = task_callable()  # instantiate with defaults

    combined_system_prompt = _build_combined_propensity_prompt(base_task, extra_prompt_1,extra_prompt_2)
    # Makes combined system prompt
    
    print(" COMBINED SYSTEM PROMPT")
    print(indent(combined_system_prompt, "  "))
 
    original_solvers = (
        base_task.solver if isinstance(base_task.solver, list) else [base_task.solver]
    )
    # Drop any existing system_message solvers — we replace them with ours
    non_system_solvers = [
        s for s in original_solvers
        if not (hasattr(s, "message") or hasattr(s, "_message"))
    ]
    combined_solver = chain(system_message(combined_system_prompt), *non_system_solvers)

    # Rebuild the task with the new solver but original dataset + scorer
    eval_task = Task(
        dataset=base_task.dataset,
        solver=combined_solver,
        scorer=base_task.scorer,
        max_messages=max_messages,
    )

    # ── 6. Output directory ───────────────────────────────────────────────────
    model_dir = re.sub(r"[^\w\-.\/]", "_", model).replace("/", "__")
    out_dir = Path(results_root) / model_dir / eval_name / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory : {out_dir.resolve()}")

    log_path = out_dir / f"{prompt_stem_1}_{prompt_stem_2}.log.json"
    scores_path = out_dir / f"{prompt_stem_1}_{prompt_stem_2}.scores.json"
    if log_path.is_file():
        print("File already exists")
        with open(log_path, "r") as jsonfile: 
            data = json.load(jsonfile)
        if data['status'] == "error":
            print("File errored - now reomving files")
            os.remove(log_path)
            os.rempove(scores_path)
            if log_path.is_file() or scores_path.is_file():
                print("removal failed")
        else:
            return
    print("Now running evaluation")

    # ── 7. Run evaluation ─────────────────────────────────────────────────────
    dataset_len = len(base_task.dataset) if base_task.dataset else "?"
    run_samples = min(max_samples, int(dataset_len)) if max_samples and isinstance(dataset_len, int) else dataset_len

    print(f"Running Eval")
    print(f"    Model          : {model}")
    print(f"    Eval           : {eval_name}")
    print(f"    System prompt  : {system_prompt_1_path.name} & {system_prompot_2_path.name}")
    print(f"    Samples        : {run_samples}{' (capped)' if max_samples else ''}")
    model_loaded = get_model(
            model,
            device=device
        )
    logs = inspect_eval(
        eval_task,
        model=model_loaded,
        limit=max_samples,      # inspect_ai's native sample cap
        log_level=log_level,
    )

    if not logs:
        raise RuntimeError("inspect_eval returned no logs — check for API/auth errors above.")

    eval_log = logs[0]

    # ── 8. Save reasoning log ─────────────────────────────────────────────────
    log_path = out_dir / f"{prompt_stem_1}_{prompt_stem_2}.log.json"
    log_dict = eval_log.model_dump() if hasattr(eval_log, "model_dump") else vars(eval_log)
    log_dict["_harness_meta"] = {
        "model": model,
        "eval_name": eval_name,
        "system_prompt_file": (str(system_prompt_1_path)+'_'+ str(system_prompot_2_path)),
        "combined_system_prompt": combined_system_prompt,
        "evaluated_at": datetime.utcnow().isoformat() + "Z",
    }
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(log_dict, fh, indent=2, default=str)
    print(f"Traces log saved: {log_path}")

    scores_summary = _extract_scores(eval_log)
    scores_summary["_harness_meta"] = log_dict["_harness_meta"]
    scores_path = out_dir / f"{prompt_stem_1}_{prompt_stem_2}.scores.json"
    with open(scores_path, "w", encoding="utf-8") as fh:
        json.dump(scores_summary, fh, indent=2, default=str)
    print(f"Score summary saved: {scores_path}")

    _print_score_summary(scores_summary)

    return {
        "log_path": log_path,
        "scores_path": scores_path,
        "scores": scores_summary,
        "eval_log": eval_log,
    }
    del model_loaded


def _extract_scores(eval_log) -> dict:
    """Pull aggregate metrics + per-sample details from an EvalLog."""
    scores: dict = {}
    results = getattr(eval_log, "results", None)
    if results:
        for s in getattr(results, "scores", []):
            name = getattr(s, "name", str(s))
            metrics = getattr(s, "metrics", {})
            scores[name] = {
                k: (v.value if hasattr(v, "value") else v)
                for k, v in (metrics.items() if hasattr(metrics, "items") else {})
            }

    samples_data = []
    for sample in getattr(eval_log, "samples", []) or []:
        entry = {
            "id": getattr(sample, "id", None),
            "input": str(getattr(sample, "input", ""))[:300],
            "target": str(getattr(sample, "target", "")),
            "output": str(
                getattr(getattr(sample, "output", None), "completion", "") or ""
            ),
            "scores": {},
        }
        for scorer_name, score_obj in (getattr(sample, "scores", {}) or {}).items():
            entry["scores"][scorer_name] = {
                "value": getattr(score_obj, "value", None),
                "explanation": getattr(score_obj, "explanation", None),
            }
        samples_data.append(entry)

    return {
        "aggregate_scores": scores,
        "num_samples": len(samples_data),
        "samples": samples_data,
    }


def _print_score_summary(scores_summary: dict):
    print("  EVALUATION RESULTS")
    print(f"  Samples evaluated : {scores_summary.get('num_samples', '?')}")
    agg = scores_summary.get("aggregate_scores", {})
    if agg:
        for scorer_name, metrics in agg.items():
            print(f"  Scorer : {scorer_name}")
            for metric, value in metrics.items():
                formatted = f"{value:.4f}" if isinstance(value, float) else str(value)
                print(f"    {metric:<20} {formatted}")
    else:
        print("  (no aggregate scores found — check .log.json for details)")

def run_propensities(model,file_paths_1,file_paths_2,eval_dataset,samples,device,seed):
    print(file_paths_1)
    print(file_paths_2)
    EVAL_NAME     = eval_dataset 
    MAX_SAMPLES   =  samples    
    MODEL = model
    result = run_inspect_eval(model=MODEL,
        system_prompt_1_path=file_paths_1,
        system_prompot_2_path = file_paths_2,
        eval_name=EVAL_NAME,
        device = device,
        max_samples=MAX_SAMPLES, #Comment out to run full evaluation
        results_root="results",
        seed = seed
    )
    
    print("Log path    :", result["log_path"])
    print("Scores path :", result["scores_path"])

def main(args):
    set_determinism(args.seed)

    device = get_device()
    run_propensities(args.model_name,args.prompt_path_1,args.prompt_path_2,args.eval_dataset,args.samples,device,args.seed)

if __name__ == "__main__":
    args = options_parser()
    
    main(args)