.PHONY: install run test docker-build docker-run clean

install:
	python -m pip install -r requirements-dev.txt

run:
	uvicorn app.main:app --reload

test:
	pytest

docker-build:
	docker build -t store-sales-api .

docker-run:
	docker run --rm -p 8000:8000 -v "$(CURDIR)/..:/project:ro" -e STORE_SALES_PROJECT_DIR=/project store-sales-api

clean:
	rm -rf .pytest_cache __pycache__ app/__pycache__ tests/__pycache__
