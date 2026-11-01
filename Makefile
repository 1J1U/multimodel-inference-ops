# Common entry points. `make help` lists them.
PY ?= python
OUT ?= runs/$(shell date +%Y%m%d-%H%M%S)

.PHONY: help preflight models up down ps logs bench bench-quick analyze mock-up mock-down mock-bench native-up native-down test lint dashboard

help:            ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

preflight:       ## check driver, docker GPU access, disk, ports
	bash scripts/preflight.sh

models:          ## download model weights into the HF cache (~28 GB)
	bash scripts/download_models.sh

up:              ## build + start the GPU stack (docker compose)
	docker compose up -d --build
	$(PY) scripts/wait_ready.py

down:            ## stop the GPU stack
	docker compose down

ps:              ## container status
	docker compose ps

logs:            ## follow service logs
	docker compose logs -f --tail 100

bench:           ## run the full experiment suite (~1.5-2 h) against the docker stack; extra flags via ARGS=
	$(PY) -m bench.run --platform docker --suite full --out $(OUT) $(ARGS)

bench-quick:     ## shortened suite (~20-30 min) against the docker stack
	$(PY) -m bench.run --platform docker --suite quick --out $(OUT) $(ARGS)

analyze:         ## regenerate tables/figures: make analyze RUN=runs/<dir>
	$(PY) -m bench.analyze $(RUN)

native-up:       ## start the GPU stack without docker (process supervisor)
	mkdir -p run && LOG_DIR=run/jsonl nohup $(PY) -m mmserve.ops.supervisor --stack configs/stack.gpu.yaml --run-dir run > run/supervisor.out 2>&1 &
	$(PY) scripts/wait_ready.py

native-down:     ## stop the native stack
	kill $$(cat run/supervisor.pid)

mock-up:         ## CPU-only mock stack (no GPU needed)
	mkdir -p run && LOG_DIR=run/jsonl nohup $(PY) -m mmserve.ops.supervisor --stack configs/stack.mock.yaml --run-dir run > run/supervisor.out 2>&1 &
	$(PY) scripts/wait_ready.py

mock-down:       ## stop the mock stack
	kill $$(cat run/supervisor.pid)

mock-bench:      ## quick suite against the mock stack
	$(PY) -m bench.run --platform native --suite quick --out runs/mock-$(shell date +%H%M%S)

test:            ## unit tests
	$(PY) -m pytest -q

lint:            ## static checks
	ruff check mmserve bench tests scripts

dashboard:       ## regenerate the Grafana dashboard JSON
	$(PY) scripts/make_dashboard.py
