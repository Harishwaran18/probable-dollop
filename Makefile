.PHONY: help install dev test lint demo serve clean

help:
@grep -E '^[a-z-]+:.*?##' $(MAKEFILE_LIST) | sed 's/:.*##/ - /'

install:  ## install runtime dependencies
pip install -e .

dev:  ## install with test + web extras
pip install -e ".[dev,app]"

test:  ## run the test suite
python -m pytest

lint:  ## static checks
ruff check .

demo:  ## generate phantoms, train, predict (CPU, a few minutes)
python -m knee_mri demo --workdir artifacts/demo

serve:  ## start the demo UI on :12000
python -m knee_mri serve --checkpoint artifacts/demo/runs/best.pt \
--cache artifacts/demo/data/cache --data artifacts/demo/data/synthetic

clean:  ## remove generated artefacts
rm -rf artifacts runs data .pytest_cache .ruff_cache
