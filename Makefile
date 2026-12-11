# LADCA reproduction harness -- convenience targets.
#
# Everything here is a thin wrapper around scripts/01..05; read the scripts for
# the full flag list. `make smoke` needs no GPU and no dataset.

PY      ?= python
DATA    ?= data/miracl
CACHE   ?= cache
RUNS    ?= runs
BACKBONE?= F2LLM-v2-330M
QRELS   ?= /path/to/qrels
LANGS   ?= ar,bn,en,id,sw,te,th,zh
TRAIN_LANGS ?= ar,bn,id,sw,te,th
ANCHORS ?= en,zh
SEEDS   ?= 42 111 123 456 789 1024
TAG     ?= ladca_s42
MAX_DOCS?= 20000

.PHONY: help test smoke toy data cache manifest train1 train2 eval shared clean

help:
	@echo "LADCA targets"
	@echo "  make test      metric/cache/evaluation checks (no downloads)"
	@echo "  make smoke     synthetic data -> hashing encoder -> evaluation"
	@echo "  make data      download MIRACL into $(DATA) (needs QRELS=...)"
	@echo "  make cache     frozen-backbone embeddings for every language"
	@echo "  make manifest  Stage I/II pairs, hard negatives, anchor index"
	@echo "  make train1    Stage I training (needs the private core)"
	@echo "  make train2    Stage II training for SEEDS=$(SEEDS)"
	@echo "  make eval      language-specific evaluation of TAG=$(TAG)"
	@echo "  make shared    shared-index evaluation of TAG=$(TAG)"
	@echo "  make clean     remove scratch outputs (.smoke, __pycache__)"

test:
	$(PY) tests/test_metrics.py

smoke: toy
	$(PY) scripts/02_build_cache.py --data .smoke/data --out .smoke/cache --tag hash \
		--encoder examples.hash_encoder:HashEncoder --langs aa,bb
	$(PY) scripts/03_make_manifest.py --data .smoke/data --out .smoke/manifests \
		--langs aa --anchor-langs bb --cache .smoke/cache --tag hash
	$(PY) scripts/05_evaluate.py --data .smoke/data --cache .smoke/cache --tag hash \
		--mode mono --out .smoke/eval
	$(PY) scripts/05_evaluate.py --data .smoke/data --cache .smoke/cache --tag hash \
		--mode shared --out .smoke/eval

toy:
	$(PY) scripts/01_prepare_data.py --source synthetic --langs aa,bb \
		--n-queries 30 --n-docs 80 --out .smoke/data

data:
	$(PY) scripts/01_prepare_data.py --source hf --langs $(LANGS) \
		--out $(DATA) --qrels-dir $(QRELS)

cache:
	$(PY) scripts/02_build_cache.py --data $(DATA) --out $(CACHE) --tag backbone \
		--encoder examples.backbone_encoder:SentenceTransformerEncoder \
		--encoder-arg model_name=$(BACKBONE)

manifest:
	$(PY) scripts/03_make_manifest.py --data $(DATA) --out $(RUNS)/manifests \
		--langs $(TRAIN_LANGS) --anchor-langs $(ANCHORS) \
		--cache $(CACHE) --tag backbone --anchor-docs 5000

train1:
	$(PY) scripts/04_train.py --stage 1 --core ladca_core \
		--manifest $(RUNS)/manifests/stage1_manifest.json \
		--config configs/stage1.json --out $(RUNS)/stage1_s42 --seed 42

train2:
	@for seed in $(SEEDS); do \
		$(PY) scripts/04_train.py --stage 2 --core ladca_core \
			--manifest $(RUNS)/manifests/stage2_manifest.json \
			--config configs/stage2.json --out $(RUNS)/stage2_s$$seed --seed $$seed || exit 1; \
	done

eval:
	$(PY) scripts/05_evaluate.py --data $(DATA) --cache $(CACHE) --tag $(TAG) \
		--mode mono --max-docs $(MAX_DOCS) --out $(RUNS)/eval

shared:
	$(PY) scripts/05_evaluate.py --data $(DATA) --cache $(CACHE) --tag $(TAG) \
		--mode shared --max-docs $(MAX_DOCS) --out $(RUNS)/eval

clean:
	$(PY) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ('.smoke',)]"
	$(PY) -c "import pathlib; [p.unlink() for p in pathlib.Path('.').rglob('*.pyc')]"
