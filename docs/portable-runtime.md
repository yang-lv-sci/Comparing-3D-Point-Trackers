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

不要把容器内的 `cuda:0` 当作宿主机 GPU 0。多卡作业的物理卡范围与服务器策略由本地调度器配置；本仓库不内置设备白名单或其他机器的历史耗时。失败段未安排重试时，队列 ETA 不承诺完整批次成功时间。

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

## HTML 实验记录

在有 `run.json` 的终态双模型五列批次上导出。只读取已验证的预测和评分；若有失败，显式标部分覆盖。`--media` 可选，用本地 FFmpeg 生成整段 MSE 极值片段，不推理和不重新打分。

```bash
python -m flow_labeling.visualization.week1_html --config configs/paths.wsl.yaml \
  --run /path/to/runs/example-run --out /path/to/report/Week1.html
# 加 --media 可导出样本对照，使用本机 PATH 上的 ffmpeg 或 --ffmpeg 指定。
```

总表使用两模型皆有效的配对视频数加权原始指标。不同测试集的距离单位和阈值不通用；混合原始权重总值仅是描述，不替代每列及正式评分。不要把 HTML、视频、预测归档或含绝对路径和设备 ID 的运行日志提交到公开仓库。
