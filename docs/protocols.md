# 公开基准协议与来源

## 统一推理接口

RGB为uint8[T,H,W,3]，查询为像素(t,x,y)，像素中心合法范围[-.5,W-.5]/[-.5,H-.5]；预测为T×N×3。所有模型共用同一帧/点ID与查询。单点维不能被squeeze吞掉；时间重排、padding、resize和内参同步转换均须记录。

GT轨迹、深度和相机外参不进入worker。ARROW可直接请求target相机或camera0参考；TAPIP/4RC/MoSE等通过自身预测几何做转换。不得用GT轨迹做窗口边界重启或额外Sim3拟合。

## ADT

固定TAPVid-3D v1.0 minival50段，最终RGB NPZ包含images_jpeg_bytes、queries_xyt、tracks_XYZ、visibility、fx_fy_cx_cy。queries_xyt转换为内部txy；tmp注释不算就绪。原包中的query可位于511.5，不得截成511。

直接调用tapnet提交c2cbab81cc06092b5f05bfe2da7bfec54e2079c9的 `tapnet/tapvid3d/evaluation/metrics.py`。与evaluate_model.py一致，将评测内参等比缩放为图像短边256的口径；官方APD为深度/焦距自适应1/2/4/8/16阈值，默认每视频median-scale，全时域评估。

官方函数不返回EPE3D；本项目额外EPE使用同一尺度、GT有效可见位置，明确标为补充指标。有原生visibility才报告OA/AJ；没有时仅为位置评分的尺度计算提供全可见占位，不伪造模型的可见性结果。

## SynthVerse Interaction/Objects/Embodied

三个子域是一套benchmark的三列。已检查官方NPY字典字段：intrinsics[T,3,3]（像素单位）、matrix_world[T,4,4]、traj_3d[T,N,3]、coords[T,N,2]、occluded[T,N]。三类真实首样例重投影验证表明matrix_world为OpenCV C2W，**不是其他Kubric数据常见的Blender轴向**；固定反投影/二维GT自检避免误用。

只读已解包RGB frames/数字.png，排除_depth/_sem。用户授权的受限NumPy白名单在独立进程中将对象NPY读为数值，不执行包内脚本。完全不可见点不构造查询；从其余点seed0选512（不足全取），各点从首个真实可见时刻查询。

直接调用TAPIP3D固定提交的 `evaluation/tapvid3d_metrics.py`，valids和查询后时间掩码保持官方修改版语义；内参使用短边256等比评测口径。与原始tapnet全时域口径不混用。EPE同尺度补充报告，数据单位不擅自换成cm。

## WorldTrack PO/DR

发布NPZ为128帧；ARROW固定配置max_frames64、frame_stride1，使用**前64帧**而不是隔帧抽样。原始tracks_XYZ为逐目标帧相机坐标：先用各帧inverse(extrinsics_w2c)转世界，再用首帧W2C转camera0。该转换有独立已知答案回归测试。

ARROW `eval/preprocess/worldtrack.py`定义PO为relative单位，其他WorldTrack为meters。官方WorldTrackTask选首帧可见且投影在图内的点，全部模型共用。指标对camera0轨迹做单一median-norm-scale，阈值0.1/0.3/0.5/1.0，EPE不通过删去预测NaN改善；不采用4RC demo的GT Sim3。

上面的 WorldTrack 数值规则适用于当前已批准的 PO。第二批本地文件来自发布目录 `ds_mini`；正式 DR 标签因缺少该目录与 Dynamic Replica 确切 50 个成员的直接对应证据而禁用，不能按替代集报告。来源与论文对照见 [公开数据审核](public_dataset_audit.md)。

## 十项核心指标

在同一视频的官方位置坐标内，令 `p = official_scale * prediction`，`e = ||p - gt||₂`，`m`为固定GT掩码：PO/DR使用有限有效GT，ADT另限GT可见，SynthVerse另限每点查询时刻及之后。预测必须完整有限，不按模型可见性／置信度缩小诊断分母。尺度拟合仍严格沿用官方函数，不用诊断mask重新拟合。

| 字段 | 单视频定义 |
|---|---|
| `apd3d` / `epe3d` | 沿用以上官方协议；ADT/SynthVerse补充EPE明确标注。 |
| `mse_pos_xyz` | `mean(e[m]²) / 3`，XYZ分量MSE。 |
| `rmse_pos_3d` | `sqrt(mean(e[m]²)) = sqrt(3 * mse_pos_xyz)`。 |
| `fde3d` / `mse_pos_xyz_terminal` | 固定实际末帧的`mean(e)`和`mean(e²)/3`。 |
| `p50` / `p90` | 该视频有效位置误差的linear分位数；另存P95。 |
| `flow_epe3d` / `mse_flow_xyz` | 同一点固定相邻帧位移误差均值和平方均值/3。 |

末帧GT无效时返回null、有效数0与原因，不能换成最后一个有效时刻。每项记录有效点／时间对数和可用视频数。空位置集合、无相邻对、无查询—终点对均不填0。`terminal_frame`为0起始数组索引，`terminal_source_frame`为真实源帧ID。

### 固定参考系的Flow

先乘官方scale，再将预测和GT共同应用评分侧 `T0_from_t = inverse(C2W[0]) @ C2W[t]`，得到camera0坐标，再差分。**相机平移不乘scale；不能对不同帧camera坐标直接相减。** PO/DR已是camera0；ADT／SynthVerse保留camera-local位置诊断，Flow单独映到camera0。

局部对是固定`(t,t+1)`，两端GT均有效才计；不跨遮挡空洞寻找下一有效帧。查询—固定末帧累计位移另列 `flow_query_end_epe3d`、`mse_flow_query_end_xyz`，按帧间隔分组，不替代必报局部Flow。可用真实时间戳时记录Δt；仅有帧ID不猜FPS。

ADT `_reference/<clip>.npz`中的相机／时间与最终RGB严格逐帧对应，只进入GroundTruth。生成按设备0、stream214-1、线性512×512/f280、顺时针90°，使用真实SDK标定／姿态；官方原始RGB均值检查容差1e-3，JPEG解码均值在freeze时另用有损压缩容差。相机旁文件内容纳入GT/评分身份，不改变模型RGB／查询。

### 单位与条件项

距离单位与平方单位分别输出：米转厘米，距离×100、MSE×10,000。PO为relative／relative²；SynthVerse和ADT当前保留数据原生单位，不作未验证的厘米业务声明。

- AJ3D/OA只在有原生visibility且官方协议适用时计算，否则null＋原因。
- `p95`是备用linear统计，不是置信区间。
- `gt.metadata['scene_flow_protocol']`可显式设置`{'accs':(.05,.05),'accr':(.1,.1)}`；仅确认meters时启用。公式为位移误差绝对阈值 **OR** 相对GT位移阈值，ε=1e-12，单位百分数。它不是位置Acc@2cm，也不是默认给所有公开列套的协议。
- `gt.metadata['survival_thresholds']`可显式指定位置单位下的阈值；要求所有点连续逐帧GT、查询从首帧开始。每点记0起始首次超阈值索引（从未失败为T），除以T后在点／阈值上求均值，输出0–1比例；条件不符则null＋原因。

## 聚合、历史复评分与效率

精度先在每视频统计，再视频等权汇总；不将不同视频的点误差池化后算P90，不对每视频MSE先平均再替代RMSE均值。各列阈值／尺度不同，不算跨列平均。各字段另报有效视频数，计数求和。完整主表及complete诊断要求同一当前评分配方、同一可信冻结集、确切序列ID全覆盖；部分诊断明确partial。混评分配方／单位／数据身份不合并。

`score`核对原始完成标记／产物hash及原存档RGB、queries、帧点ID和坐标参考后，使用原预测重算完整指标，保留原模型／权重／推理身份。新诊断代码、GT参考相机／时间只影响评分签名；真实推理输入变化拒绝复用。评分签名含prediction hash、GT hash和official+bridge recipe。原推理没测过成本则N/A，不重跑模型伪装成历史测量。

正常预测和Table E共用完整 `adapter.predict` CUDA同步计时，含预处理、几何子进程启动／加载、追踪、后处理，不含首次父模型加载、磁盘解码与写盘。NVML每10ms采样device-used峰值；`peak_device_used_bytes`是整设备峰值，`peak_vram_bytes`减去父模型加载前背景，覆盖几何子进程，也受其他并发GPU活动影响，不宣称精确逐PID归属。另存 `peak_allocated_bytes`（父进程Torch峰值）、背景和采样间隔。

Table E仍固定20段、64帧、448×448、512相同查询、5次预热，不复用跨样本几何缓存；它不替代公开列逐视频成本。内部padding/resize固定并记录，OOM后不临时减规格。B300必须实际运行。
