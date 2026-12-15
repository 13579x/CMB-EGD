# CMB-EGD核心算法

本代码包用于七年、六类别土地覆盖序列的证据门控解码，包含辅助稳定锚点选择、年份对×候选前驱类别条件化背景、漂移归一化变化证据和Viterbi联合解码。

## 使用

在本目录运行：

```bash
python -m pip install .
python examples/run_example.py
python -m egd example_output/decode_input.npz example_output/decoded.npz
python -m unittest discover -s tests -v
```

示例使用合成数据。

输入形状以年份为首轴。概率及证据为 `(7,位置数,6)`，特征为 `(7,位置数,特征数)`。类别编码依次为0林地、1灌草地、2水田、3旱地、4建设用地、5水域。栅格编码如不同，应先转换。缺失特征使用NaN。

核心接口：

- `select_anchors`：输入面板原始融合概率及校准后的分支概率，生成辅助稳定锚点路径。分支概率不能含NaN：缺失分支仍计入分支一致率的分母，应填入分类器对该分支的输出。
- `prepare_evidence`：接收64维Embedding、20维光学年度统计、73维SAR及有效NDVI旬观测数量，执行光学缺失规则。
- `fit_background`：以辅助路径的相邻年同类位置估计条件化背景。
- `change_evidence`：为各候选前驱类别计算变化证据。
- `decode`：用原始融合概率p0和变化证据联合解码。

光学20维按NDVI、EVI、NDMI、NBR排列，每项依次为mean、std、min、max、range。NBR由NIR和SWIR2计算。不要把完整分类特征向量或coverage descriptors直接作为变化证据输入。

默认门控系数0.25，非建设类别转换惩罚2，涉及建设用地的转换惩罚4.5。辅助锚点的概率修正、建设用地年份残差及1/3惩罚只用于背景估计；最终EGD使用原始p0。推理不施加建设用地面积单调约束。

数值下限、回退和缺失规则见英文README。代码包只包含时序解码，不含分类器训练和遥感特征提取。用于其他地区时，可用当地未标注面板重新估计背景。

论文：Evidence-Gated Temporal Decoding for Multi-Year Land-Cover Mapping under Non-Stationary Remote-Sensing Observations

代码仓库：https://github.com/13579x/CMB-EGD

软件版本：1.1.0

年度地图数据：https://doi.org/10.5281/zenodo.23375711

## 许可证

本代码包采用MIT许可证，完整条款见LICENSE。地图数据集采用CC BY 4.0许可。

## 配套对照与评价工具

`egd.controls` 提供论文中的全部对照方法，它们共用 `p0`、Viterbi 解码和 2/4.5 基线惩罚。

| 方法 | 证据或门控 | 调用 | 匹配倍率 |
|---|---|---|---|
| EGD | 年份对×前驱类别背景 | `fit_background(cubes, y)` | 1.000000 |
| A-agn | 年份对背景，不按类别条件化 | `fit_background(cubes, y, mode="agn")` | 1.090508 |
| A-raw | 不做漂移标准化 | `fit_background(cubes, y, mode="raw")` | 1.082662 |
| PERM | 在每个年份对内将EGD证据在位置间打乱 | `permute_evidence(z)` | 未匹配 |
| FIX | 门控固定为1 | `decode_control(p0, "FIX", m)` | 0.878126 |
| P-JS | `p0`的Jensen-Shannon散度 | `decode_control(p0, "P-JS", m)` | 1.224054 |
| P-JSnorm | 按面板标准化的Jensen-Shannon散度 | `decode_control(p0, "P-JSnorm", m, background)` | 2.395649 |

匹配倍率同时缩放两个惩罚，使各方法在开发集上的任意切换率都为2.185%，保存在 `egd.controls.MATCHED_MULTIPLIERS`；函数默认倍率为1。基于证据的方法用 `decode_evidence(p0, z, multiplier)` 解码。P-JSnorm的 `background` 由 `fit_js_background(panel_p0)` 得到。

`egd.evaluation.evaluate_change_events` 计算年度二元变化PA、UA和F1及TP、FP、FN。`tolerance=0` 要求同年份边界，`tolerance=1` 允许相差一年；每个参考事件最多匹配一个预测，多余变化及稳定位置上的变化均计入FP。`egd.evaluation.evaluate` 计算位置等权OA、稳定位置任意切换、端点指标和 `boundary_accuracy`，后者即论文中的严格保留率（在参考边界切换且前后类别都正确）。标签为 `(7,n)`，概率为 `(7,n,6)`，类别编码0-5，结果为比例；参考位置最多一次真实转换。

```bash
python examples/evaluate_npz.py input.npz metrics.csv
```

输入NPZ包含 `p0`、`z`、`reference`，可选 `panel_p0`。该示例使用倍率1。
