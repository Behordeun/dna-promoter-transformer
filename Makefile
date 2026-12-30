.PHONY: setup data ecoli human test lint bench bench-human

setup:
	uv venv .venv --python 3.11
	uv pip install --python .venv/bin/python -e ".[dev,bench]"

data:
	mkdir -p data
	curl -sL "https://archive.ics.uci.edu/static/public/67/molecular+biology+promoter+gene+sequences.zip" -o data/uci67.zip
	cd data && unzip -o uci67.zip >/dev/null

ecoli:
	.venv/bin/python -m src.train

human:
	.venv/bin/python -m src.train_human

test:
	.venv/bin/python -m pytest tests/ -q

lint:
	.venv/bin/ruff check src tests
	.venv/bin/python -m mypy --strict src

bench:
	.venv/bin/python -m src.benchmark ecoli --seeds 5
	.venv/bin/python -m src.saliency --seeds 5

# Slow on CPU (about 4 minutes per epoch for the transformer); run on a GPU.
bench-human:
	.venv/bin/python -m src.benchmark human --seeds 3
