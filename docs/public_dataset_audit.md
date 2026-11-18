# 公开评测来源与训练隔离核验

核验日期：2026-11-18。此文是本轮来源／协议说明，不是七篇论文完整数字复现声明。实际运行白名单为 `configs/datasets.lock.yaml`，实际选择为 `configs/suites/public_baselines.yaml`。

## 结论

- [`resource_manifest.json`](../metadata/resource_manifest.json) 列出选用的 SynthVerse 归档，[`datasets_test.tsv`](../metadata/datasets_test.tsv) 列出公开评测源文件；两份清单的本地用途不替代发布者的 split 证据。
- 139 个训练归档来自 `InternRobotics/SynthVerse@97273f51ae8ece58774706e1b327286122524946`。D_val 是项目从该来源按场景留出的验证集，不是发布者的官方 validation。
- ADT官方minival50属于validation。SynthVerse三个所选包来自独立Benchmark仓库，但包级train/val/test标记未明确；HF card的train指向Parquet viewer，必须单独披露。PO是WorldTrack公开mini，来源为PointOdyssey test。
- **DR候选 `ds_mini` 暂不获准以Dynamic Replica名义正式评分。** 官方论文／发布目录／DynamicReplica构造脚本之间有间接证据链，但缺少这个目录及确切50成员的直接发布映射。既不宣称已确认，也不反向断言它一定不是DR；不删、不改名、不替换原数据。
- 因此默认YAML目前是**7模型×5批准列、每模型345段，共2415个模型—视频任务**。显式选择dr/all会在模型启动前拒绝，并显示原因，而不是悄悄跳过。

## 逐列证据和协议

| 列 | 发布来源与原始路径 | 发布者split／用途 | 当前规模与口径 | 可作何种声明 |
|---|---|---|---|---|
| ADT | TAPVid-3D v1.0 `release_files/v1.0/adt/`；固定tapnet代码的 `MINIVAL_FILES['adt']` | validation/minival | 50段×300帧，原生查询，官方median与深度自适应阈值；EPE是同尺度补充指标 | 官方validation子集，不是1906段full_eval |
| Interaction | SynthVerse-Benchmark固定revision；`interaction/hand_split.tar.gz` → `hand_split/` | benchmark用途；archive split未知；Parquet viewer标train | 所选包完整100段，ID0000–0099；本地512/seed0/首可见查询和TAPIP-causal | 官方benchmark包＋本地统一查询协议，不是已证实论文原表 |
| Objects | 同仓库；`objects/object_resort.tar.gz` → `object_resort/` | 同上 | 完整120段：0000–0109、0150–0159；原片长99–100帧；相同本地查询规则 | 不能把编号缺口当漏数据；不等于全部柔性物体 |
| Embodied | 同仓库；`embodied/embodied_sort.tar.gz` → `embodied_sort/` | 同上 | 完整25段：0600–0604、1800–1804、3000–3004、6000–6004、7000–7004；233–505帧 | 官方七域中的三个所选域之一，不是全七域 |
| PO | St4RTrack WorldTrack官方Drive的 `worldtrack_release/po_mini/` | benchmark；论文声明PointOdyssey test来源 | 50段，原NPZ128帧，评前64连续帧；首帧可见且图内点全取；camera0/单median尺度 | 与ARROW的帧／query／对齐规则匹配，不代表所有基线论文的预处理 |
| DR候选 | 同发布的 `worldtrack_release/ds_mini/` | 官方benchmark目录；精确DR映射未核实 | 50个已保存NPZ，原128帧；已有历史本地DR标签的结果不再作为已核实DR证据 | **隔离候选，默认禁用正式评测** |

### 关键上游依据

1. ADT固定split源码：<https://github.com/google-deepmind/tapnet/blob/c2cbab81cc06092b5f05bfe2da7bfec54e2079c9/tapnet/tapvid3d/splits/tapvid3d_splits.py>。静态读取官方ID集合与本地50个冻结ID完全相等；MINIVAL为50，FULL_EVAL为1906。
2. TAPVid-3D论文 §3/4：<https://arxiv.org/html/2407.05921>。不能把minival50写成完整ADT测试。
3. SynthVerse论文 §2.1、§4.2/Table4、§4.3/Table5：<https://arxiv.org/html/2602.04441>；官方项目分别链接Train和Benchmark：<https://github.com/weiguangzhao/SynthVerse>。
4. SV-B固定版本：<https://huggingface.co/datasets/InternRobotics/SynthVerse-Benchmark/tree/09c5d390f267d7066282327dc626c5d47213f55f>。三个包的完整annotation成员集合与冻结集合一致，缺失／新增／annotation哈希不符均为0。本轮没有重新读取15GB归档，依赖此前已核验整包、解包成员记录与冻结结果。
5. SV-B固定card：<https://huggingface.co/datasets/InternRobotics/SynthVerse-Benchmark/blob/09c5d390f267d7066282327dc626c5d47213f55f/README.md>，其中`split: train`指向`train-00000-of-00001.parquet`。不把这个viewer标签套到TAR，也不隐瞒其存在。未发现论文明确规定本地512/seed0/首可见查询；该规则在本工程 `datasets/synthverse.py` 中。
6. SV-T固定版本：<https://huggingface.co/datasets/InternRobotics/SynthVerse/tree/97273f51ae8ece58774706e1b327286122524946>，139个所选训练包与Benchmark包的仓库、revision和原目录不同。
7. WorldTrack论文 §4.2/AppendixB.1：<https://arxiv.org/html/2504.13152>，原PO/DR test来源、各50、128帧保存/前64评测。固定README：<https://github.com/HavenFeng/St4RTrack/blob/0f9a3f44a7ebac76600cd31ec9eea5228ad7db91/README.md>。
8. DR间接链：<https://github.com/HavenFeng/St4RTrack/blob/0f9a3f44a7ebac76600cd31ec9eea5228ad7db91/data/construct_ds_bench.py> 读取`dynamic_replica_data/test`和`frame_annotations_test.jgz`，但未给`ds_mini`重命名／50成员选择映射。因此此证据不足以批准现有候选为已核实DR。
9. ARROW固定配置／任务／指标：
   - <https://github.com/ifradlin/arrow/blob/e0e1a76a1681bbdc88a9fa7f0231ffb68c261cc7/configs/eval/datasets/worldtrack.py>
   - <https://github.com/ifradlin/arrow/blob/e0e1a76a1681bbdc88a9fa7f0231ffb68c261cc7/src/arrow/eval/tasks/worldtrack.py>
   - <https://github.com/ifradlin/arrow/blob/e0e1a76a1681bbdc88a9fa7f0231ffb68c261cc7/src/arrow/eval/metrics/tracking.py>
   - <https://arxiv.org/html/2610.01314> AppendixC.1。单尺度是`median(normGT)/median(normPred)`，不是逐点ratio的median。
10. 不能声称所有论文原表一致：4RC固定脚本用Sim3/512/seed42，而ARROW用median/原配置max_side504；TAPIP3D的DATASET.md对其论文复现另指定旧tapnet/MegaSAM条件。固定来源：<https://github.com/Luo-Yihang/4RC/blob/a08ca0a5394c7c5f6a2a3423223cb98f85f84e6a/eval/track/eval_point_track.sh>、<https://github.com/zbw001/TAPIP3D/blob/4cb7e69a1687f67d56ec3e506768f51f2c581b46/DATASET.md>。

## 训练／评测隔离的检查范围

正式运行校验已审核的来源清单、冻结索引、评测角色和源文件路径；若存在本地 train/val 索引，还会检查标注及整段 RGB 指纹是否与公开评测重复。这些检查不覆盖未公开会话、同一资产的不同渲染或上游模型的训练历史。

## 版本与真实性边界

SV包有发布者SHA256与固定HF revision。WorldTrack清单中的`public-list-2026-11-16`只是本地清单日期，**不是发布者不可变版本号**；其本地哈希用于防止本机文件变更，不能叫发布者认证。`configs/datasets.lock.yaml`锁定当前六份冻结索引（DR为禁用候选）与原始测试清单的摘要；重新freeze后应重新审查，不能自动接受新集合。

操作入口：`run --suite configs/suites/public_baselines.yaml --dry-run`会展示最终模型、数据、指标、发布split、论文对应限制与预计任务数；不运行模型或外部评分。正式运行去掉`--dry-run`并指定新的`--run-id`。数据来源限制在批量run、正式infer和score入口共同执行。
