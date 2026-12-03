.PHONY: install install-gpu build dev start test e2e docker

install:
	cd backend && uv venv && uv pip install --python .venv/bin/python -e ".[dev]"
	cd frontend && npm install

install-gpu:
	cd backend && uv pip install --python .venv/bin/python -e ".[gpu,dev]"

build:
	cd frontend && npm run build

start: build
	cd backend && .venv/bin/uvicorn latentflow.main:app --host 0.0.0.0 --port 8000

dev-backend:
	cd backend && .venv/bin/uvicorn latentflow.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

test:
	cd backend && .venv/bin/pytest -v

e2e:
	cd backend && .venv/bin/python ../scripts/e2e_playwright.py

docker:
	docker compose up --build
