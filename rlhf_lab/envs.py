"""Verifiable-reward environments for GRPO.

An environment is anything with three methods:

    train_problems(cfg) -> list of problems (dicts with at least "prompt")
    eval_problems(cfg)  -> the complete, fixed eval set
    reward(completion, problem, cfg) -> float         # computed by code, not a model
    is_solved(completion, problem) -> bool

plus ``trivial_baselines(problems)``, the scores of shortcut policies that do
not read the question. Reporting those next to the trained policy is how a
shortcut is caught (see README: "GRPO found a shortcut").

Two environments ship:

* ``addition`` -- "Q: 1 + 2 =" -> "3". Reward: exact match (+ format bonus).
* ``program`` -- program synthesis graded by unit tests. The prompt shows two
  input/output examples of a hidden function ``f``; the policy writes ``f(x)``
  as an expression (e.g. ``x * 2``). The expression is *executed* on held-out
  test inputs and the reward is the fraction of tests passed. This is the same
  shape as code RL environments (write code, run the tests), scaled down to
  what a 0.8M-parameter word-level model can produce.

The program environment never calls ``eval``/``exec``. Expressions are parsed
with ``ast`` and interpreted by a whitelist evaluator (integers, ``x``, ``+``,
``-``, ``*``, unary minus, bounded size), so policy output cannot run arbitrary
code. A real code environment would run tests in an isolated sandbox process.
"""

from __future__ import annotations

import ast
import random
from collections import Counter
from typing import Dict, List, Optional

from . import data

# ----------------------------------------------------------------- addition
class AdditionEnv:
    name = "addition"

    def train_problems(self, cfg) -> List[Dict]:
        return data.make_math_examples(cfg)

    def eval_problems(self, cfg) -> List[Dict]:
        return data.math_problem_set(cfg)

    def reward(self, completion: str, problem: Dict, cfg) -> float:
        return data.math_reward(completion, problem["answer"], cfg)

    def is_solved(self, completion: str, problem: Dict) -> bool:
        return data.is_correct(completion, problem["answer"])

    def parse(self, completion: str):
        return data.parse_int(completion)

    def trivial_baselines(self, problems: List[Dict]) -> Dict[str, float]:
        return {"constant answer (most common sum)":
                data.constant_answer_baseline(problems)["solve_rate"]}


# ------------------------------------------------------------------ program
_OPS = {"add": "+", "sub": "-", "mul": "*"}
_ALLOWED_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                   ast.Mult: lambda a, b: a * b}


def safe_eval(expr: str, x: int, max_nodes: int = 15) -> Optional[int]:
    """Evaluate an integer expression in ``x`` without exec/eval.

    Returns None for anything outside the whitelist: names other than x,
    calls, attributes, large constants, deep trees, or syntax errors.
    """
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return None
    if sum(1 for _ in ast.walk(tree)) > max_nodes:
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 99:
            return n.value
        if isinstance(n, ast.Name) and n.id == "x":
            return x
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            v = ev(n.operand)
            return None if v is None else -v
        if isinstance(n, ast.BinOp) and type(n.op) in _ALLOWED_BINOPS:
            a, b = ev(n.left), ev(n.right)
            return None if a is None or b is None else _ALLOWED_BINOPS[type(n.op)](a, b)
        return None

    return ev(tree)


def _fn(op: str, c: int, x: int) -> int:
    return {"add": x + c, "sub": x - c, "mul": x * c}[op]


class ProgramEnv:
    """Infer f from two examples; graded by held-out unit tests."""

    name = "program"
    shown_inputs = (1, 2)          # examples in the prompt
    test_inputs = (3, 4, 5, 6)     # hidden unit tests

    def _problem(self, op: str, c: int) -> Dict:
        ex = " ; ".join(f"f ( {x} ) = {_fn(op, c, x)}" for x in self.shown_inputs)
        return {"prompt": f"{ex} ; f ( x ) =", "op": op, "c": c,
                "tests": [(x, _fn(op, c, x)) for x in self.test_inputs],
                "solution": f"x {_OPS[op]} {c}"}

    def all_problems(self) -> List[Dict]:
        return [self._problem(op, c) for op in _OPS for c in range(4)]

    def train_problems(self, cfg) -> List[Dict]:
        rng = random.Random(cfg.seed + 23)
        pool = self.all_problems()
        return [rng.choice(pool) for _ in range(cfg.n_math)]

    def eval_problems(self, cfg) -> List[Dict]:
        return self.all_problems()

    def format_warmup(self, cfg) -> List[Dict]:
        """(prompt, response) pairs that teach the *syntax* but not the answer.

        Each prompt is paired with a random well-formed expression chosen
        independently of the prompt, so after warm-up the model writes valid
        expressions but is right only by chance (about 1 in 12). Any
        improvement beyond that has to come from RL. This mirrors the usual
        recipe of SFT for format, RL for correctness.
        """
        rng = random.Random(cfg.seed + 29)
        pool = self.all_problems()
        return [{"prompt": rng.choice(pool)["prompt"],
                 "response": " " + rng.choice(pool)["solution"]}
                for _ in range(cfg.n_math)]

    def tests_passed(self, completion: str, problem: Dict) -> float:
        outs = [safe_eval(completion, x) for x, _ in problem["tests"]]
        return sum(o == y for o, (_, y) in zip(outs, problem["tests"])) / len(problem["tests"])

    def reward(self, completion: str, problem: Dict, cfg) -> float:
        frac = self.tests_passed(completion, problem)
        valid = safe_eval(completion, 0) is not None
        return frac + (cfg.grpo_format_bonus if valid else 0.0)

    def is_solved(self, completion: str, problem: Dict) -> bool:
        return self.tests_passed(completion, problem) == 1.0

    def parse(self, completion: str):
        return completion.strip()

    def trivial_baselines(self, problems: List[Dict]) -> Dict[str, float]:
        """Shortcuts: answer "x" always, or one fixed expression always."""
        ident = sum(self.is_solved("x", p) for p in problems) / len(problems)
        best = max(sum(self.is_solved(p2["solution"], p) for p in problems)
                   for p2 in problems) / len(problems)
        return {'always "x"': ident, "best single fixed expression": best}


ENVS = {"addition": AdditionEnv, "program": ProgramEnv}


def get_env(name: str):
    return ENVS[name]()


def vocab_corpus() -> List[str]:
    env = ProgramEnv()
    corpus = [p["prompt"] + " " + p["solution"] for p in env.all_problems()]
    corpus += ["x + - * ( ) ; =", " ".join(str(n) for n in range(-10, 40))]
    return corpus


def distinct(xs) -> int:
    return len(Counter(xs))
