"""Generate verified-correct solution trajectories on MATH Level 5.

For each problem the model samples several solutions; the first whose final
boxed answer matches the reference is kept. The measurement is then run on the
tokens of that solution.

Usage:
    python -m misroute.trajectories --out runs/traj.jsonl \
        --model allenai/OLMoE-1B-7B-0125-Instruct --target 100

Two generation backends:
    --backend hf     Hugging Face generate(). Works anywhere the measurement
                     code works. --batch-problems sets how many problems are
                     generated together; larger is faster but needs more GPU
                     memory for the attention cache.
    --backend vllm   vLLM, which keeps the GPU full by starting new sequences
                     as others finish. Install vLLM in its own environment; it
                     pins its own torch version.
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


def close_sequence(ids: list[int], eos_id: int, finished: bool = False) -> tuple[list[int], bool]:
    """Cut a generated sequence at its first end-of-sequence token.

    Returns (ids ending in EOS, True) for a completed sequence and (ids, False)
    for one that ran out of tokens. ``finished`` covers backends that report
    completion but strip the EOS token from their output.
    """
    if eos_id in ids:
        return ids[: ids.index(eos_id) + 1], True
    if finished:
        return ids + [eos_id], True
    return ids, False


class HFGenerator:
    """Batched sampling with transformers' generate()."""

    def __init__(self, args, tok):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch, self.tok, self.args = torch, tok, args
        self.model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
        self.model.to(args.device).eval()
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        torch.manual_seed(args.seed)

    def generate(self, prompts: list[list[int]]):
        torch, args = self.torch, self.args
        width = max(len(p) for p in prompts)
        input_ids = torch.full((len(prompts), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for i, p in enumerate(prompts):  # left-pad so every prompt ends where generation starts
            input_ids[i, width - len(p) :] = torch.tensor(p)
            mask[i, width - len(p) :] = 1
        with torch.no_grad():
            gen = self.model.generate(
                input_ids=input_ids.to(args.device),
                attention_mask=mask.to(args.device),
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                num_return_sequences=args.samples,
                pad_token_id=self.pad_id,
            )
        gen = gen[:, width:].reshape(len(prompts), args.samples, -1).tolist()
        eos = self.tok.eos_token_id
        return [(p, [close_sequence(ids, eos) for ids in rows]) for p, rows in zip(prompts, gen)]


class VLLMGenerator:
    """Sampling with vLLM's offline engine."""

    def __init__(self, args, tok):
        from vllm import LLM, SamplingParams

        self.tok = tok
        self.llm = LLM(model=args.model, dtype=args.dtype, seed=args.seed)
        self.params = SamplingParams(
            n=args.samples, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_new_tokens
        )
        self.send_token_ids = True

    def generate(self, prompts: list[list[int]]):
        outs = None
        if self.send_token_ids:
            try:
                outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], self.params)
            except (TypeError, ValueError, KeyError) as err:
                print(f"vLLM rejected pre-tokenised prompts ({err!r}); sending text instead", flush=True)
                self.send_token_ids = False
        if outs is None:
            outs = self.llm.generate([self.tok.decode(p) for p in prompts], self.params)
        eos = self.tok.eos_token_id
        results = []
        for p, out in zip(prompts, outs):
            # Record the prompt exactly as the engine tokenised it, so the saved
            # trajectory is the sequence the model actually saw.
            used = list(getattr(out, "prompt_token_ids", None) or p)
            samples = [
                close_sequence(list(c.token_ids), eos, finished=c.finish_reason not in (None, "length"))
                for c in out.outputs
            ]
            results.append((used, samples))
        return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output .jsonl (appended to, so runs can be resumed)")
    ap.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument(
        "--batch-problems",
        type=int,
        default=None,
        help="problems generated together (default: 4 for hf, 32 for vllm). With hf, memory grows with "
        "batch-problems x samples x max-new-tokens; lower it if the GPU runs out of memory",
    )
    ap.add_argument("--dataset", default="EleutherAI/hendrycks_math")
    ap.add_argument("--level", default="Level 5")
    ap.add_argument("--split", default="test")
    ap.add_argument("--target", type=int, default=100, help="stop once at least this many verified trajectories exist")
    ap.add_argument("--samples", type=int, default=8, help="solutions sampled per problem")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cuda", help="hf backend only")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    batch_problems = args.batch_problems or (32 if args.backend == "vllm" else 4)

    import random
    import time

    from transformers import AutoTokenizer

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in read_jsonl(out_path)}
    attempts_path = out_path.with_suffix(".attempts.jsonl")
    # A problem counts as tried once its attempt is logged; kept solutions are
    # included in case the attempt log lost its last line.
    tried = {row["id"] for row in read_jsonl(attempts_path)} | done

    problems = load_problems(args.dataset, args.level, args.split)
    random.Random(args.seed).shuffle(problems)
    pending = [prob for prob in problems if prob["id"] not in tried]
    n_done = len(done)
    if n_done >= args.target:
        print(f"already have {n_done} trajectories, nothing to do")
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    generator = (VLLMGenerator if args.backend == "vllm" else HFGenerator)(args, tok)

    def prompt_ids(problem: str) -> list[int]:
        messages = [{"role": "user", "content": INSTRUCTION + problem}]
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        return list(enc["input_ids"] if hasattr(enc, "keys") else enc)

    with open_for_append(out_path) as f_out, open_for_append(attempts_path) as f_att:
        for start in range(0, len(pending), batch_problems):
            if n_done >= args.target:
                break
            batch = pending[start : start + batch_problems]
            t0 = time.time()
            results = generator.generate([prompt_ids(prob["problem"]) for prob in batch])
            n_tokens = sum(len(ids) for _, samples in results for ids, _ in samples)
            for prob, (used_prompt, samples) in zip(batch, results):
                n_correct, kept = 0, None
                for ids, finished in samples:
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
                                "prompt_ids": used_prompt,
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
            dt = time.time() - t0
            print(f"  batch of {len(batch)} problems: {dt:.0f}s, {n_tokens / max(dt, 1e-9):.0f} tokens/s", flush=True)


if __name__ == "__main__":
    main()
