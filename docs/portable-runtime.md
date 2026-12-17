# 5090 评测改动与复现

此更新将已验证的 Week1 运行改动并入通用源码，不附带机器专用设备列表、历史估时、实验结果、权重、环境或上游源码。与 `5bdc823` 对比：

| 位置 | 原行为 | 现行为 |
|---|---|---|
| `evaluation/progress.py` | 失败或当前任务超估时，整批估时不明确 | 分开显示队列 ETA（运行＋待运行）与全批成功 ETA；补跑和出表不计入队列。真正缺少计时仍为待估。 |
| `config.py`、`evaluation/runner.py` | 同一根下同时读数据、权重并写输入包 | 可选独立模型资源根和可写输入缓存；冻结数据路径、输入/GT 审核和原配置回退均不变。 |
| `inference/inference_cost.py` | 按 NVML 索引 0 采样 | 显存按实际 CUDA GPU 的 UUID 采样，父进程同步和分配峰值绑定同一逻辑设备。TAPIP3D 几何子进程也隔离到同一 UUID。无法确认时明确失败，不猜索引。 |
| `spatrackerv2` adapter | 跟踪时保留几何前端权重；单个晚启动查询可能失去查询轴 | 可选卸载前端；单点置信度保留一维，不改变筛选阈值或多点顺序。 |
| `tapip3d` adapter、MegaSaM/CVD | 长片前端全相关体拼接、全量 BA 循环状态和 CVD 中间张量可能 OOM | 显式启用后分页前端相关体、分段轨迹填充、CPU 保留 BA 状态、长片 CVD 分块；另可选择 UniDepth 自带 PyTorch attention、长片跟踪托管内存与缓存反投影。 |
| `visualization/week1_html.py` | 标准表及逐段轨迹可视化分别导出 | 从已归档结果生成 Week1 HTML、按有效配对段数加权的原始十项、成本、可见性条件，以及可选的分模型／测试集最高与最低整段 MSE 视频。 |

不会因启用低显存选项而改变测试视频的帧数、查询数、评分方案或输入核验。新源码和实际使用的适配文件会进入推理身份；不要把旧预测重新签为新配置的产物。旧结果用于独立归档复核，按同一评分配方处理。

## 可选路径与设备隔离

参考 [`configs/paths.example.yaml`](../configs/paths.example.yaml)。`resource_root` 仍指向数据；`model_resource_root`（可省略）指向含 `weights/` 和该根下的审核摘要文件的目录。只读数据请同时显式设置可写 `input_cache_root` 和 `runs_root`。`input_cache_root` 仅设置逐段推理输入缓存；数据准备和制作效率测试包仍要求其各自资源目录可写。Track4World 的 `options.da3_path` 仍由用户设置。

每个 GPU worker 推荐用单一物理 UUID 设置 `CUDA_VISIBLE_DEVICES`。例如：

```bash
export CUDA_VISIBLE_DEVICES='<configured GPU UUID>'
export FLOW_LABELING_GPU_UUID="$CUDA_VISIBLE_DEVICES"  # 可选的额外一致性检查
```

不要把容器内的 `cuda:0` 当作宿主机 GPU 0。上面的单卡绑定示例不能直接用于并行池：启动池的父进程不应设置 `FLOW_LABELING_GPU_UUID`，也不能隐藏池中的卡。`run --gpu-uuids` 只接受 1–7 个不同的完整 UUID，正式执行时还会按 `nvidia-smi` 核对物理编号，仅允许 1–7。只使用物理 GPU 0 时省略该选项。池内普通任务各用一张卡，原生多卡任务按配置整组占用；所有团队都必须是池的子集。池模式不能与串行校准或 ETA 参考同时使用，续跑须保留池及顺序。

## 可选模型路径

```yaml
models:
  spatrackerv2:
    options:
      offload_front: true
  tapip3d:
    options:
      depth_model: dav1
      bounded_megasam: true
      unidepth_native_attention: true
      # 仅在兼容环境编译并校验后再设置：
      # managed_allocator_library: /path/to/tapip_managed_allocator.so
      # managed_allocator_sha256: <sha256-of-that-library>
```

- `bounded_megasam` 用于固定版本 MegaSaM。在 720p 前端按原顺序分块并保存原精度相关体，仍调用原生 CUDA 采样；大 BA 循环状态保存在主存，保持原有更新分组和求解步骤。CVD 超过已验证的 250M 流边像素门槛时分块，保留约束、全局分母和迭代；浮点加和顺序可能有微小差异。较小输入仍可能在未分块 CVD 中 OOM，不是通用显存保证。
- `unidepth_native_attention` 仅选择已锁定的 UniDepth fallback，禁用这一子流程不兼容的可选 Triton 路径，不安装或替换模型依赖。仍需准备锁定源和全部几何资源。
- 托管内存用于达到阈值的长片跟踪，并要求一个可见 GPU、支持 CUDA managed memory 的设备、充足主存和支持 `CUDAPluggableAllocator` / `MemPool` 的 PyTorch。CUDA 13 环境下可按以下方式编译小型运行时组件。只发布源码，不分发 `.so`：

```bash
cc -std=c11 -O2 -fPIC -shared -I"$CUDA_HOME/include" \
  scripts/tapip_managed_allocator.c -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" \
  -Wl,-z,defs -lcudart -o tapip_managed_allocator.so
sha256sum tapip_managed_allocator.so
```

- 设备采样峰值与父进程 Torch 分配峰值不是同一个量。启用托管内存时，逻辑分配可能包含主存页、超过物理显存。请保留日志中的测量口径，勿将其写为物理峰值。
- 未解决的模型预测深度空洞不填值、不删除查询，仍记录失败。保留模型源码锁、数据审核、遮挡条件及完整覆盖门槛。这个更新不是对全部片段都成功或任意环境都能运行的声明。

## Week2 五模型的整段推理路径

| 模型 | 生产改动 | 启用方式 |
|---|---|---|
| Track4World | DA3 两路导出与完整相关金字塔放入主存，ConvNeXt 按独立帧处理；保持原生 128 帧组、16 帧窗口和 8 帧步长，按原查询起始帧计算正反向，真正的双帧分支只回写原生目标。 | `week2_native_v2`，1 张卡，仍需本地 Track4World 和 DA3 权重。 |
| 4RC | 主存存放完整归一化 RGB 和 DINO 特征；完整 FP32 全局注意力按独立头分队，所有 key 保留在同一 softmax 中，按原始查询锚点恢复轨迹。 | `week2_native_v2`，3 张卡；需原生 FP32 efficient SDPA。 |
| MoSE3 | 主存保留完整序列的编码和解码状态；原生 BF16 Flash attention 仍处理完整的几何/追踪键值，保留模型原生可见性。 | `week2_native_v2`，2 张卡；需 BF16 Flash SDPA。 |
| Point4D | 固定源码的反投影在单个查询点时保留长度为 1 的点轴，原生滑窗、相机协议不变。 | 无新增开关；仍需兼容的 PyTorch/CUDA 模型环境。 |
| ARROW | 显式选择 `expandable_segments`，在新模型进程导入 Torch 前设置 allocator；不改推理算法、权重或 WorldTrack 评分。 | 可选 `memory_profile: {allocator: expandable_segments}`。 |

三个原生路径均不截断 RGB、不替换查询或降低精度。GT 留在评测父进程用于核验与评分，不进入模型工作进程；未导出原生可见性的模型不报 AJ3D/OA。缺少所需硬件、主存、显存或锁定源码时记录失败，不退回另一条路。原规格全零诊断仅证明执行路径；锁定版本另经真实多起始帧样本和首批正式任务验证，不能据此宣称任意环境或整个测试集都已跑通。

复制 `configs/paths.example.yaml` 为本机配置，设置数据、权重、冻结索引及模型解释器。对要启用的模型填写 `models.<id>.options.native_route: week2_native_v2` 和有序的 `native_gpu_uuids`，用 `nvidia-smi --query-gpu=uuid --format=csv,noheader` 查实际 UUID。第一项是该模型的逻辑 `cuda:0`，不是宿主机 0 号卡。不要同时填写不同的 `memory_profile`。可选 `native_min_free_mib` 是本机每张卡的冷启动门槛；不填则仅使用模型自己的内存保护，不表示任意显存都够。核验兼容 Blackwell 的 Torch/CUDA 构建和可用算子；仅能看到 GPU 或使用较早的 CUDA 配方不代表支持本路径。需要较多主存，同时检查容器可用主存。

```bash
# 公共清单和以上可选配置的只读预检；不加载模型，也不占卡。
flow-labeling --config /path/to/local-paths.yaml run --suite public_baselines \
  --models track4world,4rc,point4d,mose3,arrow --dry-run

# 正式单段示例，使用完整冻结输入；也可用现有 run 命令执行多个片段。
flow-labeling --config /path/to/local-paths.yaml infer \
  --model track4world --dataset interaction --sequence 0052 --run-id native-example
```

- 外层 `CUDA_VISIBLE_DEVICES` 应未设置，或已经是包含所配置队伍的完整 UUID 列表；整数掩码或隐藏卡不能被原生入口放宽。WSL/Linux 的子进程在 `runtime_root/gpu-leases/` 获取 UUID 锁并核对实际 CUDA/NVML 身份。这只协调共用同一运行根的进程，不替代宿主机资源调度；本仓库不内置私有七卡拓扑、路径或历史 ETA。
- 原生 `infer` 不支持 `--smoke`，也不进入 Table E 的驻留 worker。路径、选项、代码身份及有序队伍会保存在本次结果；变更时使用新的 run ID，不能把从旧安装得到的预测重新签为新产物。
- 队伍计时同步每张分配设备；`peak_vram_bytes` 仍是最大的单卡 NVML 增量，`team_peak_vram_bytes` 为同一采样时刻的整队增量峰值，逐 UUID 记录基线、实际设备峰值和分配峰值。并行的非本任务占用可能影响 NVML 统计；不能把整队峰值当作单卡显存。

## HTML 实验记录

在有 `run.json` 的终态双模型五列批次上导出。只读取已验证的预测和评分；若有失败，显式标部分覆盖。`--media` 可选，用本地 FFmpeg 生成整段 MSE 极值片段，不推理和不重新打分。

```bash
python -m flow_labeling.visualization.week1_html --config configs/paths.wsl.yaml \
  --run /path/to/runs/example-run --out /path/to/report/Week1.html
# 加 --media 可导出样本对照，使用本机 PATH 上的 ffmpeg 或 --ffmpeg 指定。
```

总表使用两模型皆有效的配对视频数加权原始指标。不同测试集的距离单位和阈值不通用；混合原始权重总值仅是描述，不替代每列及正式评分。不要把 HTML、视频、预测归档或含绝对路径和设备 ID 的运行日志提交到公开仓库。
