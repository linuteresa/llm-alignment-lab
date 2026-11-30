.PHONY: setup demo tiny small test test-fast seeds kl-sweep program crosscheck judge results clean stages

# Override with `make tiny PYTHON=python` if `python3` is not the right interpreter.
PYTHON ?= python3
SEEDS ?= 0 1 2 3 4

setup:
	pip install -r requirements.txt

# One-minute demo: PPO hacking a reward model, printed to the terminal.
demo:
	$(PYTHON) -m rlhf_lab.demo

# One seed of the full pipeline on the offline tiny preset (CPU, ~2 min).
tiny:
	$(PYTHON) -m rlhf_lab.run_all --preset tiny

# Full pipeline on the 135M model (downloads once; use MPS on a Mac).
small:
	$(PYTHON) -m rlhf_lab.run_all --preset small

# Unit tests (seconds) + end-to-end smoke test (~1 min).
test:
	$(PYTHON) -m pytest -q

test-fast:
	$(PYTHON) -m pytest -q tests/test_stats_and_envs.py

# --- the experiments behind sample_results/ (resumable) ---------------------
# Pipeline over several seeds, every number with a 95% CI (~2 min per seed).
seeds:
	$(PYTHON) -m rlhf_lab.multiseed --preset tiny --seeds $(SEEDS)

# PPO KL-coefficient sweep: where does PPO tip into reward hacking? (~10 min after `seeds`)
kl-sweep:
	$(PYTHON) -m rlhf_lab.kl_sweep --preset tiny --seeds $(SEEDS)

# GRPO on program synthesis graded by unit tests (~5 min per seed).
program:
	$(PYTHON) -m rlhf_lab.program_task --seeds $(SEEDS)

results: seeds kl-sweep program

# Our DPO loss vs Hugging Face TRL's on the same models (needs: pip install trl datasets).
crosscheck:
	$(PYTHON) crosscheck/trl_dpo.py --run_dir outputs/seeds/seed_0

# Re-score seed 0 with an LLM judge (set JUDGE_MODEL and JUDGE_BASE_URL or ANTHROPIC_API_KEY).
judge:
	$(PYTHON) -m rlhf_lab.llm_judge --run_dir outputs/seeds/seed_0

# Run individual stages against an existing outputs/ dir.
stages:
	$(PYTHON) -m rlhf_lab.sft --preset tiny
	$(PYTHON) -m rlhf_lab.reward_model --preset tiny
	$(PYTHON) -m rlhf_lab.ppo --preset tiny
	$(PYTHON) -m rlhf_lab.dpo --preset tiny
	$(PYTHON) -m rlhf_lab.grpo --preset tiny
	$(PYTHON) -m rlhf_lab.evaluate --preset tiny
	$(PYTHON) -m rlhf_lab.analysis --preset tiny

clean:
	rm -rf outputs outputs_* .pytest_cache **/__pycache__ __pycache__
