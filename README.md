# Project 2 · 分类器可视化（Iris）

用 Matplotlib 画出分类器在 Iris 数据集上的预测：二维决策区域与类别概率（Task 1），二分类模型在三维特征空间中的决策平面与概率（Task 2–3），以及一个自选扩展（Task 4）：回放训练过程，并分析哪些位置靠近决策平面。

![训练过程回放](outputs/learning_replay.gif)

![项目流程总览](docs/overview.png)

## 复现结果

已在 Windows 11 上用以下版本测试通过：Python 3.13.5、numpy 2.5.4、matplotlib 3.11.2、scikit-learn 1.9.1、Pillow 12.3.0。matplotlib 至少需要 3.7，因为用到了三维坐标面颜色的 rcParams 和 `loc="outside ..."` 图例。

```bash
git clone https://github.com/kal1sza/python-project2-visualization.git
cd python-project2-visualization
python -m pip install -r requirements.txt

python main.py --completed     # Task 1–3：6 张核心图，约 6 秒
python extension.py            # Task 4：3 张图 + 1 个 GIF，约 1 分钟
python extension.py --no-gif   # 只出 3 张图，跳过 GIF
python docs/make_overview.py   # （可选）重画上面的流程总览图
```

所有输出写入 `outputs/`。`main.py` 是课程提供的代码，未作修改。两条命令的关键输出：

```
$ python main.py --completed
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
...
Unfinished plotting calls: 0

$ python extension.py
SAVED classifier_comparison
SAVED plane_margin {'half': np.float64(0.2923545917439276), 'inside': 18, 'probes_near': 329}
replay check: max |recomputed - recorded accuracy| = 0.00e+00
SAVED learning_snapshots at epochs [0, 15, 81, 300]
SAVED learning_replay.gif
```

`replay check` 一行表示：用保存的 301 组参数重新计算出的准确率，与 `learning_history.csv` 里的记录完全一致。

> 图中英文使用 Windows 自带的 Segoe UI 字体；其他系统会自动换用 Helvetica / Arial / DejaVu Sans，图形内容不变，只是字形略有差异。`docs/make_overview.py` 还需要一款中文字体（Microsoft YaHei，或 Noto Sans CJK SC / PingFang SC），绘图任务本身不需要。

## 输出一览

| 文件 | 任务 | 内容 |
| --- | --- | --- |
| `logistic_regions.png` / `forest_regions.png` | Task 1 | 花瓣长 x₃ × 花瓣宽 x₄ 平面上的预测区域（浅色底）、150 朵实测花（深色点）；点的颜色与底色不一致的花加黑圈 |
| `logistic_probabilities.png` / `forest_probabilities.png` | Task 1 | 三个品种各一张概率图，统一 0–1 色标，虚线是决策边界 |
| `boundary_3d.png` | Task 2 | versicolor / virginica 二分类模型的 P(virginica) = 0.5 平面，标注平面方程 |
| `probability_3d.png` | Task 3 | 11×15×11 = 1815 个探针点按 P(virginica) 着色（橙 → 灰 → 青，灰色表示两类概率接近） |
| `classifier_comparison.png` | Task 4 · E1 | 两个分类器并排对比，标题写明验证准确率，只圈出验证集上分错的花 |
| `plane_margin.png` | Task 4 · E2 | 哪些位置靠近决策平面：三维视图 + 沿平面法向的一维 sigmoid 曲线 |
| `learning_snapshots.png` | Task 4 · E3 | 回放 epoch 0 / 15 / 81 / 300 的决策区域，配训练与验证准确率曲线 |
| `learning_replay.gif` | Task 4 · E4 | 完整训练过程动画（106 帧） |

## 主要结果

| | 逻辑回归 | 随机森林 |
| --- | --- | --- |
| 验证集准确率（45 朵） | 41 / 45 = 91.1 % | 43 / 45 = 95.6 % |
| 决策边界形状 | 直线（线性） | 阶梯状、平行于坐标轴 |
| 验证集错分 | 4 朵，都在 versicolor / virginica 交界处 | 2 朵，也在交界处 |

三维二分类模型用全部 100 朵花拟合，没有留验证集，所以下面的数字都是训练集上的结果：

- 拟合出的平面：s = −0.61·x₂ + 2.79·x₃ + 2.44·x₄ − 15.98 = 0，100 朵里有 3 朵落在平面错误一侧。
- 概率只取决于花到平面的距离：q = σ(‖w‖·距离)，其中 ‖w‖ = 3.76 /cm。
- 0.25 < q < 0.75 对应平面两侧各 0.29 cm 的范围，100 朵花里有 18 朵落在这个范围内。

## 文件结构

```
main.py            课程提供：数据划分、标准化、拟合模型，调用 tasks.py（未修改）
tasks.py           Task 1–3 的四个绘图函数，以及 Task 4 的 draw_frame
viz_style.py       统一的配色、字体和图例工具，所有图共用
extension.py       Task 4 扩展：E1–E4
docs/make_overview.py   README 和报告里的流程总览图
data/              课程提供的 learning_states.npz、learning_history.csv
outputs/           全部输出图
```

## 实现要点

- **注释与类型注解**：所有函数都带类型注解；四个必做函数的 docstring 写明参数含义、单位和数组形状，关键步骤有行内注释。
- **两个文件分工**：`tasks.py` 只负责画图，模型在 `main.py` / `extension.py` 里拟合后传进来；颜色和坐标轴名称都来自 `viz_style.py`。所以同一个品种在每张图里颜色都一样：setosa 蓝、versicolor 橙、virginica 青。
- **`plot_regions`**：底色先用 `pcolormesh` 按探针点逐格精确填色，再对每一类的 0/1 指示图做轻微平滑后用 `contourf` 重画，消除斜线边界上一格宽的锯齿。实测花用深色点叠加；点的颜色与底色不一致的花最后画，并加黑圈。
- **`plot_probabilities`**：每个品种用自己颜色的渐变色带，色标统一为 0–1（每 0.1 一档）。虚线画在 P_k − max_{j≠k} P_j = 0 处，也就是第 k 类不再是最可能类别的位置，与区域图中的边界一致。
- **`plot_boundary_3d`**：由 w·x + b = 0 解出系数绝对值最大的那个特征（这里是 x₃），这样平面不会被数据范围截出锯齿状边缘。图上标出平面方程和落在错误一侧的 3 朵花。
- **`plot_probability_3d`**：概率列号按 `model.classes_` 查找，不写死（这里 `classes_ = [1, 2]`，virginica 在第 1 列）。用发散色带，q = 0.5 处是灰色，让两类概率接近的区域一眼可见。
- **`draw_frame`**：保存的 (W, b) 对应标准化后的输入，所以先用训练集上拟合的 scaler 变换网格，再取 argmax 得到每个网格点的预测类别，不重新训练。

## 个人贡献

`main.py` 和 `data/` 是课程提供的。`tasks.py` 中 4 个必做函数和 `draw_frame` 的实现，以及 `viz_style.py`、`extension.py`、`docs/make_overview.py` 全部由本人完成。
