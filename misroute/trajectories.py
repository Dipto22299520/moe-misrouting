"""Generate verified-correct solution trajectories on MATH Level 5.

For each problem the model samples several solutions; the first whose final
boxed answer matches the reference is kept. The measurement is then run on the
tokens of that solution.

Usage:
    python -m misroute.trajectories --out runs/traj.jsonl \
        --model allenai/OLMoE-1B-7B-0125-Instruct --target 100
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .io import open_for_append, read_jsonl

SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]

INSTRUCTION = (
    "Solve the following math problem. Show your reasoning step by step, "
    "then give the final answer in the form \\boxed{answer}.\n\n"
)


def last_boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...} (or \\fbox{...}) in text, braces balanced."""
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        return None
    start, depth = starts[-1], 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


def normalize_answer(ans: str) -> str:
    """Light normalisation so equivalent LaTeX answers compare equal as strings.

    Deliberately conservative: it only removes formatting, never evaluates, so
    it can miss equivalent answers (1/2 vs 0.5) but should not accept wrong ones.
    """
    s = ans.strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", s)
    for a, b in [("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""),
                 ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""), ("\\$", ""), ("$", ""),
                 ("^\\circ", ""), ("^{\\circ}", ""), ("\\%", ""), ("%", "")]:
        s = s.replace(a, b)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)  # \frac12 -> \frac{1}{2}
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)  # "x = 5" -> "5"
    s = s.replace(" ", "").rstrip(".")
    s = re.sub(r"(\d),(?=\d{3}(?:\D|$))", r"\1", s)  # 1,000 -> 1000
    if s.startswith("."):
        s = "0" + s
    return s


def is_correct(response: str, reference_solution: str) -> bool:
    got, want = last_boxed(response), last_boxed(reference_solution)
    return got is not None and want is not None and normalize_answer(got) == normalize_answer(want)


def load_problems(dataset: str, level: str, split: str):
    from datasets import load_dataset

    problems = []
    for subject in SUBJECTS:
        for i, row in enumerate(load_dataset(dataset, subject, split=split)):
            if row["level"] == level and last_boxed(row["solution"]) is not None:
                problems.append({"id": f"{subject}-{i}", **row})
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output .jsonl (appended to, so runs can be resumed)")
    ap.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct")
    ap.add_argument("--dataset", default="EleutherAI/hendrycks_math")
    ap.add_argument("--level", default="Level 5")
    ap.add_argument("--split", default="test")
    ap.add_argument("--target", type=int, default=100, help="stop after this many verified trajectories")
    ap.add_argument("--samples", type=int, default=8, help="solutions sampled per problem")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import random

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in read_jsonl(out_path)}
    attempts_path = out_path.with_suffix(".attempts.jsonl")
    # A problem counts as tried once its attempt is logged; kept solutions are
    # included in case the attempt log lost its last line.
    tried = {row["id"] for row in read_jsonl(attempts_path)} | done

    problems = load_problems(args.dataset, args.level, args.split)
    random.Random(args.seed).shuffle(problems)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    model.to(args.device).eval()
    torch.manual_seed(args.seed)

    n_done = len(done)
    with open_for_append(out_path) as f_out, open_for_append(attempts_path) as f_att:
        for prob in problems:
            if n_done >= args.target:
                break
            if prob["id"] in tried:
                continue
            messages = [{"role": "user", "content": INSTRUCTION + prob["problem"]}]
            prompt_ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
            if not torch.is_tensor(prompt_ids):  # newer versions return a BatchEncoding
                prompt_ids = prompt_ids["input_ids"]
            prompt_ids = prompt_ids.to(args.device)
            with torch.no_grad():
                gen = model.generate(
                    prompt_ids,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    num_return_sequences=args.samples,
                    pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                )
            n_prompt = prompt_ids.shape[1]
            n_correct, kept = 0, None
            for seq in gen[:, n_prompt:]:
                ids = seq.tolist()
                # Cut at the first end-of-sequence token; drop padding after it.
                if tok.eos_token_id in ids:
                    ids = ids[: ids.index(tok.eos_token_id) + 1]
                    finished = True
                else:
                    finished = False
                text = tok.decode(ids, skip_special_tokens=True)
                if finished and is_correct(text, prob["solution"]):
                    n_correct += 1
                    if kept is None:
                        kept = {"ids": ids, "text": text}
            if kept is not None:
                n_done += 1
                f_out.write(
                    json.dumps(
                        {
                            "id": prob["id"],
                            "subject": prob["type"],
                            "level": prob["level"],
                            "problem": prob["problem"],
                            "reference_answer": last_boxed(prob["solution"]),
                            "response": kept["text"],
                            "prompt_ids": prompt_ids[0].tolist(),
                            "response_ids": kept["ids"],
                            "samples": args.samples,
                            "samples_correct": n_correct,
                        }
                    )
                    + "\n"
                )
                f_out.flush()
            f_att.write(json.dumps({"id": prob["id"], "samples": args.samples, "correct": n_correct}) + "\n")
            f_att.flush()
            print(f"{prob['id']}: {n_correct}/{args.samples} correct | kept {n_done}/{args.target}", flush=True)


if __name__ == "__main__":
    main()
