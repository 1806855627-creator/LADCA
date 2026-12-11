# LADCA

**面向多语言检索的语言偏好缓解：语言感知的双阶段校准框架**

> 本仓库是 LADCA 论文产物的**公开可运行部分**：完整复现流程、数据/向量缓存/评测工具链，
> 以及论文中的参考数值。两个 LADCA 核心模块及其训练循环**不在本仓库中**，
> 具体范围见 [发布说明](docs/08-release-policy.md)。

多语言检索模型把所有语言映射到同一个向量空间，但各语言的排序质量并不均衡：
较弱语言中的相关段落，常常排不到较强语言中不太相关的段落之前。LADCA 在**冻结**的
骨干模型之上校准这种排序，只使用各语言内部的标注数据——不需要平行语料、不需要机器
翻译的正例、也不需要生成侧监督。在 8 个 MIRACL 语言上，宏观 NDCG@10 从 **0.6811
提升到 0.7516**，语言间 Gini 系数从 **0.1334 降到 0.0934**，而英文和中文基本不变。

## 仓库范围

| | |
|---|---|
| ✅ **公开** | 数据规范化与预处理、向量缓存、难负例/锚点清单、Stage I 与 Stage II 协议（配置+文档）、检索评测、全部指标、参考结果、发布前检查清单 |
| 🔒 **不公开** | Stage I 表示补偿模块、Stage II 残差校准模块、训练循环、模型权重、论文源码 |

凡是决定“结果是否可信”的部分都是公开的；不公开的是方法的**实现**（方法本身在论文与
[docs/01-method.md](docs/01-method.md) 中已完整描述），通过 `--core` 两函数接口接入。

## 方法概述

```
冻结编码器  ──►  Stage I：语言相关的表示补偿
                 （共享 CharCNN，卷积核 {2,3,4,5} + 各语言门控投影）
                            │
                            ▼
                 Stage II：语言条件的近恒等残差
                 (I + βℓWℓ)，仅非锚点语言；英/中保持严格恒等
                            │
                            ▼
                 校准后的余弦相似度 → 排序
```

* **Stage I** 用对称 InfoNCE 增强语言内部表示，单独带来 +0.0295 宏观 NDCG@10。
* **Stage II** 用同语言难负例三元组（margin 0.3）保持语言内排序，用英/中段落的软锚点
  提供弱跨语言引导（K=10，无需平行语料），并约束残差矩阵近似正交。单独带来 +0.0683；
  两个阶段的单独增益**不可直接相加**，完整模型总增益为 +0.0705。
* **推理**只需一次骨干前向 + 每个文本一个 `d × d` 乘积；锚点检索只在训练时使用。
* **开销**：新增 12.51M 参数（占 334.3M 骨干的 3.74%），权重约 47.7 MB。

完整公式与超参数见 [docs/01-method.md](docs/01-method.md)。

## 流程

```
MIRACL ──► 01_prepare_data ──► 02_build_cache ──► 05_evaluate   （骨干基线行）
                                     │                  ▲
                                     ▼                  │
                             03_make_manifest ──► 04_train（先 Stage 1，再 Stage 2）
                                                        │
                                                        ▼
                                              02_build_cache（校准后的向量）
```

## 快速开始

```bash
git clone <本仓库地址> LADCA && cd LADCA
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python tests/test_metrics.py   # 16 项检查，无需下载模型
make smoke                     # 合成数据 -> 哈希编码器 -> 完整评测
```

`make smoke` 不需要 GPU 和数据，用来验证所有路径、张量形状和 id 映射是正确的。

### 在 MIRACL 上复现骨干基线

```bash
export DATA=data/miracl CACHE=cache RUNS=runs BACKBONE=/models/F2LLM-v2-330M

python scripts/01_prepare_data.py --source hf \
    --langs ar,bn,en,id,sw,te,th,zh --out $DATA --qrels-dir /path/to/qrels

python scripts/02_build_cache.py --data $DATA --out $CACHE --tag backbone \
    --encoder examples.backbone_encoder:SentenceTransformerEncoder \
    --encoder-arg model_name=$BACKBONE --encoder-arg device=cuda:0

python scripts/05_evaluate.py --data $DATA --cache $CACHE --tag backbone \
    --mode mono --max-docs 20000 --out $RUNS/eval
# 预期宏观 NDCG@10 = 0.6811
```

训练阶段使用同样的清单与评测入口，6 个种子的完整流程见
[复现手册](docs/07-reproduce.md)。

### 完整流程（可直接复制）

```bash
export DATA=data/miracl CACHE=cache RUNS=runs BACKBONE=/models/F2LLM-v2-330M

# 1) 规范化数据集
python scripts/01_prepare_data.py --source hf \
    --langs ar,bn,en,id,sw,te,th,zh --out $DATA --qrels-dir /path/to/qrels

# 2) 冻结骨干向量缓存 + 基线行（预期 0.6811）
python scripts/02_build_cache.py --data $DATA --out $CACHE --tag backbone \
    --encoder examples.backbone_encoder:SentenceTransformerEncoder \
    --encoder-arg model_name=$BACKBONE
python scripts/05_evaluate.py --data $DATA --cache $CACHE --tag backbone \
    --mode mono --max-docs 20000 --out $RUNS/eval

# 3) 训练三元组、难负例与锚点索引
python scripts/03_make_manifest.py --data $DATA --out $RUNS/manifests \
    --langs ar,bn,id,sw,te,th --anchor-langs en,zh \
    --cache $CACHE --tag backbone --anchor-docs 5000

# 4) Stage I、Stage II（需要私有 core；加 --dry-run 只检查配置）
python scripts/04_train.py --stage 1 --core ladca_core \
    --manifest $RUNS/manifests/stage1_manifest.json \
    --config configs/stage1.json --out $RUNS/stage1_s42 --seed 42
python scripts/04_train.py --stage 2 --core ladca_core \
    --manifest $RUNS/manifests/stage2_manifest.json \
    --config configs/stage2.json --out $RUNS/stage2_s42 --seed 42

# 5) 校准向量缓存 + 单语言索引 / 共享索引评测
python scripts/02_build_cache.py --data $DATA --out $CACHE --tag ladca_s42 \
    --encoder ladca_core.encoder:LADCAEncoder \
    --encoder-arg ckpt=$RUNS/stage2_s42/best.pt
python scripts/05_evaluate.py --data $DATA --cache $CACHE --tag ladca_s42 \
    --mode mono --max-docs 20000 --out $RUNS/eval
python scripts/05_evaluate.py --data $DATA --cache $CACHE --tag ladca_s42 \
    --mode shared --max-docs 20000 --out $RUNS/eval
```

## 预期结果

8 个 MIRACL 语言，NDCG@10；受训模型为 6 个 Stage II 种子的均值，Stage I 固定。

| 配置 | 宏观 NDCG@10 | Gini ↓ | 标准差 ↓ | Jain ↑ |
|---|---|---|---|---|
| 骨干（冻结 F2LLM-v2-330M） | 0.6811 | 0.1334 | 0.1742 | 0.9458 |
| 仅 Stage II | 0.7494 ± 0.0011 | 0.0947 | 0.1345 | 0.9726 |
| **LADCA** | **0.7516** ± 0.0015 | **0.0934** | **0.1332** | **0.9733** |

增益集中在基线较弱的语言：斯瓦希里 +0.1527、阿拉伯语 +0.1091、印尼语 +0.1012、
泰卢固语 +0.0773、泰语 +0.0740、孟加拉语 +0.0489；英文与中文变化 +0.0004。
逐语言数值、消融、共享索引与跨骨干结果见 [`results/`](results/)。

## 目录结构

```
LADCA/
├── configs/            stage1.json、stage2.json、eval.json（论文全部超参数）
├── docs/               方法、环境、数据、Stage I/II 协议、评测、复现手册、发布说明
├── ladca/              公共工具包（io、cache、retrieval、metrics、report、api）
├── scripts/            01…05 流程入口
├── examples/           哈希编码器、骨干编码器、核心模块接口模板
├── tests/              指标 / 缓存 / 评测自检
└── results/            论文表格 CSV 与来源说明
```

## 接口约定

构建缓存只需要一个编码器：

```python
class Encoder:
    embed_dim: int
    def encode(self, texts, lang=None, batch_size=64) -> np.ndarray:
        """返回 (len(texts), embed_dim)，已做 L2 归一化"""
```

因此私有 LADCA 权重、LoRA 适配器或第三方模型都用同一套排序代码评测：

```bash
python scripts/02_build_cache.py --data $DATA --out $CACHE --tag ladca_s42 \
    --encoder ladca_core.encoder:LADCAEncoder --encoder-arg ckpt=runs/stage2_s42/best.pt
```

训练核心是任意可导入的包，需提供
`train_stage1(config, manifest, out_dir)` 与
`train_stage2(config, manifest, out_dir)`；`scripts/04_train.py` 负责解析配置、写出
`plan.json` 并记录返回的摘要。checkpoint 字段约定见
[`examples/core_stub.py`](examples/core_stub.py)。

## 文档

建议顺序：[方法](docs/01-method.md) → [环境](docs/02-setup.md) →
[数据](docs/03-data.md) → [Stage I](docs/04-stage1.md) →
[Stage II](docs/05-stage2.md) → [评测](docs/06-evaluation.md) →
[复现](docs/07-reproduce.md)。若要把这套结构用于自己的论文发布，先读
[发布前检查清单](docs/08-release-policy.md)。

## 引用

```bibtex
@article{ladca2027,
  title  = {LADCA: Language-Aware Dual-Stage Calibration for Mitigating
            Language Preference in Multilingual Retrieval},
  author = {Ma, Longxuan and Yang, Ying and Du, Zekai and Huang, Yuxin},
  year   = {2027},
  note   = {Under review}
}
```

## 许可与联系

本仓库的工具链代码采用 MIT 许可（见 [`LICENSE`](LICENSE)）；不公开的模块、checkpoint
与权重不在该许可范围内，仅面向研究用途按需提供，详见
[发布说明](docs/08-release-policy.md)。MIRACL 与骨干模型各自遵循其原始许可。

协议与评测问题请开 issue；代码或权重的获取请求请联系第一作者。
