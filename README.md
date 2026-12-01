# 3D Flow Labeling for World Models

仓库：`3D-Flow-Labeling-Model-4-World-Model`。安装后的命令为 `flow-labeling`；也可用 `python -m flow_labeling`。可视化仍使用独立入口 `python -m flow_labeling.visualization`。

本项目从单目 RGB 视频和点查询预测 3D 轨迹，统一运行 TAPIP3D、SpatialTrackerV2、Track4World、4RC、Point4D、MoSE3 和 ARROW 七个官方基线。代码包含本地数据准备、独立评分、续跑、报告和效率测量，不包含训练循环或自有模型。模型只接收 RGB 和查询；评测真值只进入评分。

## 代码结构：先看这里

源码都在 [`src/flow_labeling/`](src/flow_labeling/)。三个运行阶段和训练数据准备各有目录：

| 职责 | 主要源码 | 怎么进入 |
|---|---|---|
| 数据准备 | [`datasets/`](src/flow_labeling/datasets/)：解包、冻结、场景划分与训练数据读取 | `flow-labeling datasets prepare --scope all`（预览；加 `--execute` 才写数据） |
| **训练数据，不是模型训练** | [`datasets/training_data.py`](src/flow_labeling/datasets/training_data.py)：构建 `D_train`／`D_val`，读取 RGB、深度和标注 | 随数据准备生成索引；**还没有训练入口或优化器循环**。 |
| GPU 推理 | [`inference/worker.py`](src/flow_labeling/inference/worker.py)、[`inference/adapters/`](src/flow_labeling/inference/adapters/)：加载模型和执行预测 | `flow-labeling infer …`；加 `--smoke` 只做短片推理、不评分。 |
| 测评 | [`evaluation/runner.py`](src/flow_labeling/evaluation/runner.py) 调度，[`evaluation/protocols.py`](src/flow_labeling/evaluation/protocols.py) 评分，[`evaluation/reporting.py`](src/flow_labeling/evaluation/reporting.py) 导出指标 | `flow-labeling run …`、`score --run …`、`report --run …`。 |
| CPU 可视化 | [`visualization/`](src/flow_labeling/visualization/)：从存档生成预测／GT 视频与最差案例 | `python -m flow_labeling.visualization case …` 或 `worst …`，不重新推理或评分。 |

[`configs/`](configs/) 存放路径和评测 YAML；[`scripts/`](scripts/) 只用于环境准备和 CUDA 扩展构建。顶层 `cli.py` 负责转发命令，`contracts.py`、`geometry.py`、`storage.py` 等是各阶段共用的接口和工具。预测、报告和视频的存放路径不随源码移动。

## 1. 配置环境

在 Linux 或 WSL2 Ubuntu 22.04（模型推理需要兼容的 NVIDIA GPU）中，从仓库根目录以源码检出和 editable 安装方式运行；不提供独立 wheel。使用 `uv` 创建 Python 环境：

```bash
uv venv --python 3.11 ~/.cache/flow_labeling/envs/core
source ~/.cache/flow_labeling/envs/core/bin/activate
uv pip install -e .
cp -n configs/paths.example.yaml configs/paths.wsl.yaml
```

修改 `configs/paths.wsl.yaml` 的 `resource_root`，指向数据和权重目录。数据只读或权重单独挂载时，可用 `model_resource_root`、`input_cache_root` 和 `runs_root` 分离模型资源及可写位置。使用 Track4World 时也修改 `models.track4world.options.da3_path`。如自建配置，从模板保留 `metadata_root: ./metadata` 和 `reports_root: ./results`，并将 `--config` 放在子命令之前。视频可视化另需 `uv pip install imageio-ffmpeg`，或使用 `--ffmpeg` 指定本地程序。

[5090 评测改动与复现](docs/portable-runtime.md)记录了低显存选项、五个模型的长片改动、原生多卡路径的显式 UUID 配置、CUDA 成本口径和实验记录导出。默认运行方式不变。

## 2. 准备上游模型和数据

**模型源码。** [源码锁](configs/models.lock.yaml) 给出每个模型及评分器的仓库和 Git 提交。将选用的仓库检出到 `~/.cache/flow_labeling/git_source/<模型 ID>`，保持干净的固定提交，如 ARROW：

```bash
runtime="$HOME/.cache/flow_labeling"
mkdir -p "$runtime/git_source"
git clone https://github.com/ifradlin/arrow.git "$runtime/git_source/arrow"
git -C "$runtime/git_source/arrow" checkout --detach e0e1a76a1681bbdc88a9fa7f0231ffb68c261cc7
bash scripts/bootstrap_wsl.sh --model arrow          # 预览环境安装命令
bash scripts/bootstrap_wsl.sh --model arrow --execute # 安装所选环境
```

各模型独立使用 [Python/Torch/CUDA 配方](environments/models.yaml)。如果使用 ARROW 以外的模型评测 PO，仍须准备 ARROW 源码和评分环境；评测 ADT 需要固定 `tapnet` 源码，评测 SynthVerse 需要固定 TAPIP3D 源码。部分模型还需要本地几何依赖：SpatialTrackerV2 / Track4World 见[依赖版本锁](environments/transitive.lock.yaml)，Track4World 另需 [DA3 权重](configs/geometry-extra.lock.yaml)，TAPIP3D 另需 MegaSaM、DINOv2 源码、几何权重和[原生 CUDA 扩展](environments/builds.lock.yaml)。原生构建入口为 `scripts/build_tapip_extensions.py`；bootstrap 不代替这些手工步骤，也不下载数据和权重。

**数据和权重。** 按各发布者条款取得文件，将其放到 `resource_root` 中对应的 `relative_path`：

- [模型权重](metadata/model_weights.tsv)与 [DA3 额外权重](configs/geometry-extra.lock.yaml)：模型权重按 Hugging Face revision 或原发布记录锁定，不能用模型源码 Git SHA 代替。
- [公开评测输入](metadata/datasets_test.tsv)：最快上手是选 ARROW + PO，将 `cab_e_3rd_1.npz` 放在 `raw/test/worldtrack/po_mini/`；整列正式评测需要清单内全部 50 个 PO 文件。ADT 的 `tmp/` 仅含轨迹标注，需另按 [tapnet](https://github.com/google-deepmind/tapnet/tree/c2cbab81cc06092b5f05bfe2da7bfec54e2079c9/tapnet/tapvid3d) 准备带 RGB 的 minival 和对应 `_reference/` 相机／时间文件；原始组件需要另行取得授权，本仓库不分发。SynthVerse 需要对应归档的校验和解包记录。
- [SynthVerse 归档](metadata/resource_manifest.json)：包含公开评测三域及可选的训练／验证数据。`python -m flow_labeling datasets prepare --scope all` 只预览；`--scope train --execute` 解包并划分场景。若仅需解包三个公开归档，可用 `python -m flow_labeling.datasets.prepare --config configs/paths.wsl.yaml --groups test_sv`。原始 `--scope test --execute` 批量准备另外依赖 ADT 本地组件记录 `_adt_download_status/status.json`、`runtime_root/envs/data_adt` 以及用于冻结候选的 `ds_mini`；这不是运行已准备的五个正式评测列的前置步骤。准备命令不训练、不下载数据。

正式评测使用[冻结的公开索引](metadata/frozen)验证输入，不能用任意同名文件替代。没有发布者 SHA-256 的文件使用本项目审核过的本地散列；它们不是发布者认证。对新建的资源目录和 runtime 目录，安装这些文本清单（已存在的文件不覆盖）：

```bash
resource_root=/data/flow_labeling  # 与配置文件一致
runtime="$HOME/.cache/flow_labeling"
mkdir -p "$runtime/datasets" "$resource_root/_download_status"
cp -n metadata/frozen/*.json "$runtime/datasets/"
cp -n metadata/approved-local-sha256.txt "$resource_root/_download_status/LOCAL_SHA256SUMS.txt"
```

若已有 `LOCAL_SHA256SUMS.txt`，需核对并补充缺失的受审散列，不能把不匹配的文件重新记为通过。`datasets check` 和 `doctor` 仅预检，不修复或下载。

## 3. 运行推理与评测

```bash
# 单序列短输入试跑，不计入正式评分
python -m flow_labeling doctor --models arrow
python -m flow_labeling infer --model arrow --dataset po --sequence cab_e_3rd_1 --smoke --run-id arrow-smoke

# 准备完整的 PO 列之后，预览并运行正式评测
flow-labeling datasets check --dataset po
flow-labeling run --suite public_baselines --models arrow --datasets po --dry-run
flow-labeling run --suite public_baselines --models arrow --datasets po --run-id arrow-po --resume
flow-labeling score --run arrow-po  # 可选：从已有预测重新评分
flow-labeling report --run arrow-po --formats csv,md,tex
```

去掉 `--models` 和 `--datasets` 可选择 [完整套件](configs/suites/public_baselines.yaml)：七个基线、五个已审核公开数据列，共 2,415 个模型—视频任务。DR 候选的来源身份未得到直接验证，不进入正式评测。切换模型或数据范围时使用新 `--run-id`；一次试跑或不完整覆盖不会生成正式全列分数。预测保存在 `resource_root/runs/baselines/<run-id>/`，表格默认保存在 `results/<run-id>/`。[评分口径](docs/protocols.md)和[数据来源审核](docs/public_dataset_audit.md)说明了指标及各列限制。

如需单独测量效率，先从冻结的 PO 派生固定规格输入，再执行基准：

```bash
python -m flow_labeling datasets efficiency --run-id table-e-4090 --datasets po
python -m flow_labeling benchmark --suite table_e --device-profile rtx4090 --model arrow \
  --manifest "$HOME/.cache/flow_labeling/benchmarks/table-e-4090.json"
```
