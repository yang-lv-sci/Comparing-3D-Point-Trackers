# 3D Flow Labeling for World Models

从单目 RGB 视频和指定的像素查询点预测 3D 轨迹，评估位置误差和相邻帧位移（Flow），并生成预测与真值的对照视频。所有模型使用相同的公开输入；模型进程不读取评测真值。仓库提供推理、评分和可视化代码，不分发上游模型源码、权重、视频或实验结果，也不包含训练循环。

**八模型评测请显式指定 `--suite eight_models`。** 该套件包括 TAPIP3D、SpatialTrackerV2、Track4World、4RC、Point4D、MoSE3、ARROW 和 Pi4。每个模型评测 345 段视频，共 40 个模型与数据列组合、2,760 项计划任务。任务数不代表已完成的推理或实测成绩。

| 公开评测列 | ID | 视频数 | `resource_root` 下的输入目录 |
|---|---|---:|---|
| TAPVid-3D ADT minival | `adt` | 50 | `raw/test/tapvid3d/adt/minival/` |
| SynthVerse Interaction | `interaction` | 100 | `raw/test/synthverse/interaction/` |
| SynthVerse Objects | `objects` | 120 | `raw/test/synthverse/objects/` |
| SynthVerse Embodied | `embodied` | 25 | `raw/test/synthverse/embodied/` |
| WorldTrack PO | `po` | 50 | `raw/test/worldtrack/po_mini/` |

三个 SynthVerse 子域属于同一套基准。DR 候选 `ds_mini` 的发布身份尚未核实，不进入正式评测。各列协议和单位不同，不计算跨列总平均。详见[数据来源](docs/public_dataset_audit.md)和[指标定义](docs/protocols.md)。

## 1. 从仓库根目录开始

以下命令用于 Linux / WSL2 的 Bash，假定已准备好兼容的核心 Python 环境和各模型的独立运行环境。请在同一终端中执行，重新打开终端后需恢复工作目录和变量。

```bash
git clone https://github.com/yang-lv-sci/3D-Flow-Labeling-Model-4-World-Model.git
cd 3D-Flow-Labeling-Model-4-World-Model
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
cfg=configs/paths.wsl.yaml
cp -n configs/paths.example.yaml "$cfg"
python -m flow_labeling --help
```

下文统一使用 `python -m flow_labeling`，已安装的 `flow-labeling` 命令等价。全局参数 `--config` 放在子命令之前。`cp -n` 保留已有配置；从旧版本升级时，请手动将模板中的 `pi4: {}` 加到已有的 `models:` 下。

编辑 **`$cfg` 指向的本地文件**，不要在公开模板里填写真实机器信息。示例见 [`configs/paths.example.yaml`](configs/paths.example.yaml)。

| 配置项 | 如何填写 |
|---|---|
| `resource_root` | 上表各数据目录共同的根，默认示例为 `/data/flow_labeling`。 |
| `model_resource_root` | 可选。包含 `weights/` 和权重校验记录的根，省略时使用 `resource_root`。 |
| `runtime_root` | 包含 `git_source/`、`envs/`、`datasets/` 的可写目录，示例为 `~/.cache/flow_labeling`。 |
| `metadata_root` | 保留 `./metadata`，使用仓库自带的公开清单，无需仓库外的项目文件。 |
| `input_cache_root`、`runs_root` | 默认在 `resource_root` 下的 `cache/flow_labeling/inputs/` 和 `runs/baselines/`。数据只读时两项都要改到可写位置。 |
| `reports_root` | 模板写到 `./results`。相对路径均从运行命令的目录解析。 |

## 2. 准备模型、数据和索引

### 上游源码与权重

按[模型与评分器版本锁](configs/models.lock.yaml)检出对应仓库及 Git 提交，保持上游源码干净。模型默认使用 `runtime_root/git_source/<模型 ID>/` 和 `runtime_root/envs/<模型 ID>/bin/python`。自定义位置可在 `models.<模型 ID>` 填 `source` 和 `python`，建议用绝对路径。模型 ID 见[八模型套件](configs/suites/eight_models.yaml)。

按[权重清单](metadata/model_weights.tsv)的 `relative_path` 放置文件，权重的 Hugging Face revision 与[源码提交](metadata/code_revisions.json)不能混用。运行时不会联网补下载。

- **Pi4**：模板的 `pi4: {}` 按上述目录加载 `git_source/pi4` 和 `envs/pi4/bin/python`，权重为 `weights/Pi4/model.safetensors`。默认使用原生预测；遇到非有限 XYZ 会报错。仅当需要研究出画外推时，才把空映射替换为 `pi4: {options: {finite_extension: edge-depth-ray-v1}}`，使用新的批次名，并将结果标注为非原生。
- **Track4World**：除主权重外需要 [DA3 嵌套权重](configs/geometry-extra.lock.yaml)。将 `models.track4world.options.da3_path` 设为实际含 `config.json` 和 `model.safetensors` 的绝对目录，修改资源根时一并更新。
- **SpatialTrackerV2 / TAPIP3D**：前者需 Front 和 Offline 两部分；后者需要清单中 `support` 类几何资源及匹配的本地扩展。资源不全时不能只靠跟踪头权重推理。
- **评分器**：请在 `runtime_root/git_source/` 下保留 `tapnet`（ADT）、`tapip3d`（SynthVerse）、`arrow`（PO）。PO 另用 `runtime_root/envs/arrow/bin/python` 独立评分。即使只测试其他模型，评分器仍须就绪。

### 公开输入

按[公开数据源清单](metadata/datasets_test.tsv)和各发布者条款准备数据。不需要为五列评测准备训练集或 DR 候选。

- **ADT**：`minival/tmp/` 只有注释。需另行取得授权的原始数据，按 [TAPVid-3D](https://github.com/google-deepmind/tapnet/tree/c2cbab81cc06092b5f05bfe2da7bfec54e2079c9/tapnet/tapvid3d) 准备带 RGB 的 50 个 NPZ，放在 `minival/`；相机和时间参考放在 `minival/_reference/`，仅用于评分。
- **SynthVerse**：保留[三个评测归档](metadata/resource_manifest.json)的 `test_sv` 相对路径。若只有这些归档且资源根可写，执行 `python -m flow_labeling.datasets.prepare --config "$cfg" --groups test_sv` 会实际校验并解包。已准备好的目录应保留 `.complete.json`、场景标注和 `frames/`，不要重复启动解包任务。
- **PO**：直接放置 `po_mini/` 的 50 个公开 NPZ。按协议使用前 64 个连续帧，不需自行裁剪。

### 安装随仓库提供的校验清单

以下变量要与 `$cfg` 一致。若设置了 `model_resource_root`，将 `assets` 指向该根目录。已有清单不会被覆盖；若目标文件已存在，请先比对版本并补齐缺项，不要绕过校验。只读资源请由资源维护者预先放好对应文件。

```bash
runtime="$HOME/.cache/flow_labeling"
assets=/data/flow_labeling
mkdir -p "$runtime/datasets" "$assets/_download_status"
cp -n metadata/frozen/*.json "$runtime/datasets/"
cp -n metadata/approved-local-sha256.txt "$assets/_download_status/LOCAL_SHA256SUMS.txt"
```

[冻结索引](metadata/frozen/)记录视频身份、路径和输入摘要，不包含视频本身。发布者未给出 SHA-256 的文件使用项目审核时记录的[本地散列](metadata/approved-local-sha256.txt)，它不是发布者认证。不要通过重新冻结或替换散列来掩盖输入差异。

## 3. 先预检，不启动推理

```bash
python -m flow_labeling --config "$cfg" doctor \
  --models tapip3d,spatrackerv2,track4world,4rc,point4d,mose3,arrow,pi4
for domain in adt interaction objects embodied po; do
  python -m flow_labeling --config "$cfg" datasets check --dataset "$domain" || break
done
python -m flow_labeling --config "$cfg" run --suite eight_models --dry-run
```

`doctor --models all` 为兼容旧流程只检查七模型，故上面显式列出八个 ID。遇到缺项请先按输出排查解释器、源码和权重。`datasets check` 检查发现情况并抽查样本；`--dry-run` 校验套件和冻结输入范围，**不会加载模型，也不验证 GPU 是否能完成推理**。

八模型预检应显示 `status: ready`、`will_run_inference: false`、`expected_video_tasks: 2760`；默认 `pi4_mode: native`。省略 `--suite` 仍使用[七模型套件](configs/suites/public_baselines.yaml)，计划数为 2,415。[双模型套件](configs/suites/tapip3d_spatrackerv2.yaml)也保留。

## 4. 运行评测与断点续跑

先选一种调度方式。下面的 `run` 命令会执行真实推理并评分。串行指逐个调度视频任务，不代表每个模型只能使用一张卡。

```bash
run_id=eight-formal-v1
python -m flow_labeling --config "$cfg" run --suite eight_models \
  --run-id "$run_id" --resume
```

中断后用相同配置和 `run_id` 重复命令。只有签名和产物校验均匹配的预测才会复用。变更数据、模型范围、Pi4 模式、原生配置、GPU 池或卡的顺序时，请使用新的 `run_id`。不要同时向同一批次启动两个写入进程。

### RTX 5090：按需配置单段协作与多任务并行

这两项可以独立使用。先用 `nvidia-smi --query-gpu=index,uuid --format=csv` 查物理编号和完整 UUID。

- **同一段视频使用指定设备**：在模板对应模型的 `options` 中启用 `native_route: week2_native_v2`，按顺序填写 `native_gpu_uuids`。Track4World 用 1 张、4RC 用 3 张、MoSE3 用 2 张，首张为主卡。该路径只接受正式冻结输入，不支持 `--smoke`。默认不启用；长片能否运行取决于硬件和配置。
- **ADT 加速和相机导出**：上述三个模型可在原生路径下设置 `adt_speed_revision: 2`，只加速 300 帧、512×512 的正式 ADT 输入。`export_camera: true` 另存 `camera-parameters.npz`，是模型预测的相机参数，不是真值。MoSE3 的版本 1 加速不支持相机导出。
- **并行运行多个任务**：`--gpu-uuids` 接受逗号分隔的 1–7 个不同的完整 UUID。当前池模式仅允许物理 GPU **1–7**，正式启动时才核对物理编号。只有物理 GPU 0 时请用上面的串行命令。池要包含所有配置的协作卡，父进程不能固定 `FLOW_LABELING_GPU_UUID` 或隐藏池内设备。普通任务每次使用一张卡，协作任务按整组调度。

并行示例（替换占位符后使用，不要与串行命令同时执行）：

```bash
GPU_UUIDS='<完整 UUID 1>,<完整 UUID 2>,<完整 UUID 3>'
run_id=eight-pool-v1
python -m flow_labeling --config "$cfg" run --suite eight_models \
  --gpu-uuids "$GPU_UUIDS" --dry-run
# 预检通过后再运行：
python -m flow_labeling --config "$cfg" run --suite eight_models \
  --gpu-uuids "$GPU_UUIDS" --run-id "$run_id" --resume
```

[运行策略与显存口径](docs/portable-runtime.md)说明了长序列处理和多卡测量方式。各卡峰值与同一采样时刻的整队峰值不同；不要把 5090 视频任务的耗时当作其他设备的固定效率面板成绩。

## 5. 导表与可视化

批次运行时查看 `runs_root/<run_id>/progress.json`，结束后检查 `run.json` 中的任务状态。保留原始数据、冻结索引和预测目录，再从同一终端运行：

```bash
python -m flow_labeling --config "$cfg" report --run "$run_id" --formats csv,md,tex
python -m flow_labeling.visualization --config "$cfg" gallery --run "$run_id" \
  --output "./results/$run_id/review/gallery-01"
```

- **报告**：默认在 `./results/<run_id>/` 查看 `tables.md`、`accuracy.csv`、`per_video.csv` 和 `tables.json`。正式分数要求整列序列覆盖完整、评分版本一致；缺失、失败、OOM 或部分覆盖不记为零。
- **画廊**：提供可用的 `imageio-ffmpeg` 或在 `gallery` 后加 `--ffmpeg /path/to/ffmpeg`。输出必须是新的目录，不能放在 `runs_root` 下。打开 `index.html`，连同 `review.json`、视频和海报一起保留。默认逐列选取全部参与模型共同有效的视频，按各模型的位置 MSE 与 Flow MSE 之和展示最小和最大案例；没有交集就不补样本。可加 `--models arrow,pi4` 限定对照模型。`case --native-camera` 可复核带相机文件的 `camera` 坐标预测，PO 使用默认投影。
- **重新评分**：仅当评分逻辑发生变化且原预测仍兼容时，执行 `python -m flow_labeling --config "$cfg" score --run "$run_id"`，再重新导表。它会更新批次评分记录；仅查看表格或视频不需要执行 `score`。

源码入口：[数据与索引](src/flow_labeling/datasets/) · [模型适配器](src/flow_labeling/inference/adapters/) · [运行与评分](src/flow_labeling/evaluation/) · [可视化](src/flow_labeling/visualization/)。
