.PHONY: run test bench docker sample clean

run:
	uv sync --frozen
	OMP_NUM_THREADS=1 uv run python -m illiquid.cli run --in data --out out

test:
	uv sync --frozen
	OMP_NUM_THREADS=1 uv run pytest

bench:
	uv sync --frozen
	OMP_NUM_THREADS=1 uv run python -m illiquid.cli bench --out out

sample:
	OMP_NUM_THREADS=1 uv run python scripts/make_sample.py --out data

docker:
	docker build -t illiquid-valuation .
	docker run --rm -v "$$(pwd)/out:/app/out" illiquid-valuation

clean:
	rm -rf out .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
