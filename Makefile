.PHONY: setup tiny small test clean stages

# Override with `make tiny PYTHON=python` if `python` is on your PATH.
PYTHON ?= python3

setup:
	pip install -r requirements.txt

# Full pipeline on the offline tiny preset (CPU, a couple of minutes).
tiny:
	$(PYTHON) -m rlhf_lab.run_all --preset tiny

# Full pipeline on the 135M model (downloads once; use MPS on a Mac).
small:
	$(PYTHON) -m rlhf_lab.run_all --preset small

# Fast correctness tests (offline, CPU).
test:
	$(PYTHON) tests/test_smoke.py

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
