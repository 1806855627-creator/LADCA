# LADCA

**Language-Aware Dual-Stage Calibration for Mitigating Language Preference in Multilingual Retrieval**

[![status](https://img.shields.io/badge/paper-under%20review-lightgrey)](#citation)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](#quick-start)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> This repository is the **public, runnable half** of the LADCA artifact: the
> reproduction protocol, the data/embedding/evaluation harness and the reference
> numbers. The two LADCA modules and their training loops are distributed
> separately and are **not** included here -- see
> [release policy](docs/08-release-policy.md).

Multilingual retrievers embed every language into one space, yet their ranking
quality is uneven: a relevant passage in a weaker language is often ranked below
a less relevant passage in a stronger one. LADCA calibrates that ranking on top
of a **frozen** backbone, using only per-language relevance judgements -- no
parallel corpora, no machine-translated positives, no generation-side
supervision. On eight MIRACL languages it raises macro NDCG@10 from **0.6811 to
0.7516** and cuts the language-wise Gini coefficient from **0.1334 to 0.0934**,
while leaving the two strongest languages essentially unchanged.

## What is in the box

| | |
|---|---|
| ✅ **Released** | data preparation, embedding caches, negative/anchor manifests, Stage I & II protocols (configs + docs), retrieval evaluation, all metrics, expected numbers, release checklist |
| 🔒 **Withheld** | Stage I representation module, Stage II residual calibration module, training loop, checkpoints/weights, paper source |

Everything that decides whether a reported number is trustworthy is public. The
withheld part is an *implementation* of the method described in the paper and in
[docs/01-method.md](docs/01-method.md), loaded through a two-function interface
(`--core`, see [contracts](#plug-in-contracts)).

## Method at a glance

```
frozen encoder  ──►  Stage I: language-specific representation compensation
                     (shared CharCNN k∈{2,3,4,5} + per-language gated projection)
                              │
                              ▼
                     Stage II: language-conditioned near-identity residual
                     (I + βℓWℓ), ℓ ∉ {en, zh}; anchors stay exactly identity
                              │
                              ▼
                     calibrated cosine similarity → ranking
```

* **Stage I** improves within-language representations with a symmetric
  InfoNCE objective; standalone it adds +0.0295 macro NDCG@10.
* **Stage II** preserves language-internal ranking with hard-negative triplets
  (margin 0.3), adds weak soft-anchor guidance from English and Chinese passages
  (K = 10, no parallel data), and keeps each residual near-orthonormal. Standalone
  it adds +0.0683; the two standalone gains are not additive, and the full model
  reaches +0.0705.
* **Inference** is one backbone forward pass plus a `d × d` product per text;
  the anchor search exists only during training.
* **Cost**: 12.51M added parameters (3.74% of the 334.3M backbone), 47.7 MB of
  checkpoints.

Full formulation: [docs/01-method.md](docs/01-method.md).

## Pipeline

```
MIRACL ──► 01_prepare_data ──► 02_build_cache ──► 05_evaluate  (Backbone row)
                                     │                  ▲
                                     ▼                  │
                             03_make_manifest ──► 04_train (stage 1, then 2)
                                                        │
                                                        ▼
                                              02_build_cache (calibrated)
```

| Step | Script | Output |
|---|---|---|
| 1 | `01_prepare_data.py` | `data/miracl/{queries,corpus,qrels}/<lang>.json` |
| 2 | `02_build_cache.py` | `cache/<tag>_{docs,q,docids,qids}_<lang>.*` |
| 3 | `03_make_manifest.py` | `runs/manifests/` pairs, anchor index, held-out query ids |
| 4 | `04_train.py --stage 1\|2` | `runs/stage*/best.pt` (via the private core) |
| 5 | `05_evaluate.py` | `runs/eval/eval_<tag>_<mode>.{json,md}` |

## Quick start

```bash
git clone <this-repository> LADCA && cd LADCA
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tests/test_metrics.py   # 16 checks, no model download
make smoke                     # synthetic data -> hashing encoder -> evaluation
```

`make smoke` needs no GPU and no dataset; it exercises every path, shape and id
mapping in the pipeline.

### Reproduce the backbone row on MIRACL

```bash
export DATA=data/miracl CACHE=cache RUNS=runs BACKBONE=/models/F2LLM-v2-330M

python scripts/01_prepare_data.py --source hf \
    --langs ar,bn,en,id,sw,te,th,zh --out $DATA --qrels-dir /path/to/qrels

python scripts/02_build_cache.py --data $DATA --out $CACHE --tag backbone \
    --encoder examples.backbone_encoder:SentenceTransformerEncoder \
    --encoder-arg model_name=$BACKBONE --encoder-arg device=cuda:0

python scripts/05_evaluate.py --data $DATA --cache $CACHE --tag backbone \
    --mode mono --max-docs 20000 --out $RUNS/eval
# expected macro NDCG@10 = 0.6811
```

Stage I/II training then runs through the same manifests and the same evaluator;
see the [runbook](docs/07-reproduce.md) for the six-seed grid, or `make help`.

### Full sequence (all five steps)

```bash
export DATA=data/miracl CACHE=cache RUNS=runs BACKBONE=/models/F2LLM-v2-330M

# 1) normalized dataset
python scripts/01_prepare_data.py --source hf \
    --langs ar,bn,en,id,sw,te,th,zh --out $DATA --qrels-dir /path/to/qrels

# 2) frozen-backbone cache and the baseline row (expected 0.6811)
python scripts/02_build_cache.py --data $DATA --out $CACHE --tag backbone \
    --encoder examples.backbone_encoder:SentenceTransformerEncoder \
    --encoder-arg model_name=$BACKBONE
python scripts/05_evaluate.py --data $DATA --cache $CACHE --tag backbone \
    --mode mono --max-docs 20000 --out $RUNS/eval

# 3) training pairs, hard negatives and the anchor index
python scripts/03_make_manifest.py --data $DATA --out $RUNS/manifests \
    --langs ar,bn,id,sw,te,th --anchor-langs en,zh \
    --cache $CACHE --tag backbone --anchor-docs 5000

# 4) Stage I, then Stage II (needs the private core; add --dry-run to just inspect)
python scripts/04_train.py --stage 1 --core ladca_core \
    --manifest $RUNS/manifests/stage1_manifest.json \
    --config configs/stage1.json --out $RUNS/stage1_s42 --seed 42
python scripts/04_train.py --stage 2 --core ladca_core \
    --manifest $RUNS/manifests/stage2_manifest.json \
    --config configs/stage2.json --out $RUNS/stage2_s42 --seed 42

# 5) calibrated embeddings, language-specific and shared-index evaluation
python scripts/02_build_cache.py --data $DATA --out $CACHE --tag ladca_s42 \
    --encoder ladca_core.encoder:LADCAEncoder \
    --encoder-arg ckpt=$RUNS/stage2_s42/best.pt
python scripts/05_evaluate.py --data $DATA --cache $CACHE --tag ladca_s42 \
    --mode mono --max-docs 20000 --out $RUNS/eval
python scripts/05_evaluate.py --data $DATA --cache $CACHE --tag ladca_s42 \
    --mode shared --max-docs 20000 --out $RUNS/eval
```

## Expected results

Eight MIRACL languages, NDCG@10, six Stage-II seeds for trained models, fixed
Stage-I checkpoint.

| Configuration | Macro NDCG@10 | Gini ↓ | Std ↓ | Jain ↑ |
|---|---|---|---|---|
| Backbone (frozen F2LLM-v2-330M) | 0.6811 | 0.1334 | 0.1742 | 0.9458 |
| Stage II only | 0.7494 ± 0.0011 | 0.0947 | 0.1345 | 0.9726 |
| **LADCA** | **0.7516** ± 0.0015 | **0.0934** | **0.1332** | **0.9733** |

Per-language gains concentrate where the baseline is weak: Swahili +0.1527,
Arabic +0.1091, Indonesian +0.1012, Telugu +0.0773, Thai +0.0740, Bengali
+0.0489; English and Chinese move by +0.0004. Per-language values, ablations,
shared-index results and cross-backbone deltas are in [`results/`](results/).

## Repository layout

```
LADCA/
├── configs/            stage1.json, stage2.json, eval.json  (all paper hyper-parameters)
├── docs/
│   ├── 01-method.md        formulation, notation, hyper-parameters
│   ├── 02-setup.md         environment, backbone, troubleshooting
│   ├── 03-data.md          MIRACL, normalized layout, splits, audit
│   ├── 04-stage1.md        Stage I protocol, artefacts, sanity checks
│   ├── 05-stage2.md        Stage II protocol, anchors, sanity checks
│   ├── 06-evaluation.md    retrieval protocol and disparity metrics
│   ├── 07-reproduce.md     end-to-end runbook
│   └── 08-release-policy.md what is withheld + pre-upload checklist
├── ladca/              harness package (io, cache, retrieval, metrics, report, api)
├── scripts/            01…05 pipeline entry points
├── examples/           hash encoder, backbone encoder, core stub
├── tests/              metric / cache / evaluation checks
└── results/            paper tables as CSV + provenance notes
```

## Plug-in contracts

**An encoder** (used to build a cache) only needs:

```python
class Encoder:
    embed_dim: int
    def encode(self, texts, lang=None, batch_size=64) -> np.ndarray:
        """(len(texts), embed_dim), L2-normalized"""
```

so a private LADCA checkpoint, a LoRA adapter or a third-party model is graded
with the identical ranking code:

```bash
python scripts/02_build_cache.py --data $DATA --out $CACHE --tag ladca_s42 \
    --encoder ladca_core.encoder:LADCAEncoder --encoder-arg ckpt=runs/stage2_s42/best.pt
```

**A training core** is any importable package exposing
`train_stage1(config, manifest, out_dir)` and
`train_stage2(config, manifest, out_dir)`; `scripts/04_train.py` resolves the
config, writes `plan.json` and records the returned summary.
[`examples/core_stub.py`](examples/core_stub.py) documents the expected
checkpoint keys.

## Docs

Start with [method](docs/01-method.md), then [setup](docs/02-setup.md),
[data](docs/03-data.md), [Stage I](docs/04-stage1.md),
[Stage II](docs/05-stage2.md), [evaluation](docs/06-evaluation.md), and the
[runbook](docs/07-reproduce.md). If you are reusing this layout for your own
release, read [the checklist](docs/08-release-policy.md).

## Citation

```bibtex
@article{ladca2027,
  title  = {LADCA: Language-Aware Dual-Stage Calibration for Mitigating
            Language Preference in Multilingual Retrieval},
  author = {Ma, Longxuan and Yang, Ying and Du, Zekai and Huang, Yuxin},
  year   = {2027},
  note   = {Under review}
}
```

The citation will be updated with the venue and the final bibliography entry
when the paper is published. Machine-readable metadata is in
[`CITATION.cff`](CITATION.cff).

## License and contact

The harness in this repository is released under the MIT license
([`LICENSE`](LICENSE)). The withheld modules, checkpoints and weights are **not**
covered by it and are provided on request for research use -- see
[release policy](docs/08-release-policy.md). MIRACL and the backbone keep their
own licenses.

Questions about the protocol or the evaluation: open an issue. Requests for the
implementation or weights: contact the first author.
