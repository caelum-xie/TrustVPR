# TrustVPR

人工智能课程项目。当前在 Gardens Point 和 Nordland-Part-2020 上比较 Pixel、HOG 和三种冻结的预训练模型 ResNet18、DINOv2 ViT-S/14、SALAD。

## 快速开始

TrustVPR 研究如何在给定完整聚合配额下，把额外计算分配给更可能被纠正的查询。支持读取已有实验记录，也可从数据集重新构建特征。详细实验命令见下文。

![共享骨干与双骨干对照](results/shared_t4/shared.png)

| 入口 | 内容 |
| --- | --- |
| [共享骨干](trustvpr/shared_t4.py) | ViT-B/14 全局检索与按需局部聚合 |
| [净收益模型](trustvpr/gain_routing.py) · [预算控制](trustvpr/online_budget.py) | 纠错收益排序和已知长度的整段配额 |
| [消融实验](results/ablation/report.md) | 同机延迟、准确率与置信区间 |
| [失败分析](results/week4/report.md) · [图表](results/week4/figures) | 逐帧复盘、门控解释和误差统计 |

使用 Python 3.11 及以上版本，在项目根目录运行。仅运行 Pixel 和 HOG 时可单独安装 requirements.txt。完整实验建议先按硬件安装配套的 PyTorch 和 torchvision，再安装研究依赖。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS 使用 source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests
python -m trustvpr.ablation_report
```

最后一条命令从随仓库提供的实测记录重建消融报告的表格和图，无需下载图像或使用 GPU。实测配置、路段划分和局限见各实验目录内的 protocol.json 及报告。数据集、预训练权重、虚拟环境、含数据集原图的图集和浏览器仅在本地生成。使用第三方数据和模型时请遵守各自许可。

## 核心方法之一 · 预期纠错收益驱动的预算约束自适应推理

在给定 SALAD 调用配额下，TrustVPR 优先处理最可能因回退而得到正确结果的查询。DINOv2 ViT-S/14 完成首轮检索后，从相似度分布提取七个特征。多分类逻辑回归估计 SALAD 纠正错误、保持命中状态、把正确结果改错的概率。在线优先级为

$$G(x)=P(\text{纠正}\mid x)-P(\text{改错}\mid x).$$

每条序列有已知长度 N，目标调用率为 b，初始配额为 ⌊Nb⌋。控制器用历史 64 个分数和剩余配额决定是否回退。在线决策只读取当前 DINOv2 检索结果和过去的状态。SALAD 接管后直接返回其预测，跳过时返回 DINOv2 预测。该方法控制全序列调用次数，不能保证任意时间窗口内的吞吐或延迟。

训练及回放运行 `python -m trustvpr.gain_routing`。部署接口为 [PriorityBudget](trustvpr/gain_routing.py) 和 [OnlineRetrieval.infer](trustvpr/adaptive.py) 的 `learned_priority` 策略。每条新序列独立初始化控制器。参见[冻结的模型参数](results/gain_routing/models.json)、[等配额精度实验](results/gain_routing/comparison.csv)和 [T4 同机对照](results/gain_t4/comparison.csv)。

### 共享骨干的自适应推理

共享版复用 SALAD 的 ViT-B/14 特征，以 256 维全局向量检索，净收益控制器按需启用局部聚合。详见[模型与推理实现](trustvpr/shared_t4.py)、[同机实测汇总](results/shared_t4/comparison.csv)和[精度与延迟曲线](results/shared_t4/shared.png)。原双骨干级联保留为对照。

## 运行 Gardens Point 实验

从 [Gardens Point 官方数据页](https://zenodo.org/records/4590133) 下载 `GardensPointWalking.zip`，放入项目的 `data` 目录。程序直接读 ZIP，并核对官方 MD5 `1284fe9747dd5cb3e6c3358b37ae361f`。无需解压。

在项目根目录运行以下命令。Python 需要 3.11 或更新版本。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
foreach ($experiment in 'GP1', 'GP2', 'GP3') {
    foreach ($method in 'pixel', 'hog') {
        .venv\Scripts\python.exe -m trustvpr.benchmark --experiment $experiment --method $method
        if ($LASTEXITCODE -ne 0) { throw "$experiment $method 运行失败" }
    }
}
```

## 评价协议

用图像文件名中的帧编号配对。参考候选与查询的帧编号相差不超过 2 时视为命中。Recall@K 表示前 K 个候选中至少有一个命中的查询比例。数据和评价协议可以参考 [Gardens Point 官方数据页](https://zenodo.org/records/4590133) 和 [Gardens Point 帧容差的公开评测](https://imr.ciirc.cvut.cz/uploads/Papers-pdfs/Camara20icra.pdf#page=4)。

Pixel 和 HOG 都将灰度图双线性缩放至 64 × 48。Pixel 展开像素值。HOG 使用 scikit-image，设定 9 个方向分箱、8 × 8 像素单元、2 × 2 单元的块和 L2-Hys 块归一化，得到 1,260 维描述子。[scikit-image HOG 文档](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.hog)

所有描述子均经 L2 归一化后进行精确余弦检索。相似度相同时按参考帧编号升序返回。

## 运行预训练 ResNet18

使用 Torchvision 的 ImageNet-1K `IMAGENET1K_V1` 权重，采用 RGB 输入、短边缩放至 256 和 224 × 224 中心裁剪。按官方均值和标准差归一化。分类头用恒等映射替换，在 `eval()` 和 `inference_mode()` 下导出 512 维全局平均池化特征，所有参数均冻结。[Torchvision ResNet18 权重与预处理](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

首次运行时将官方权重存入 `data/weights/`，加载前核对 SHA-256。每条原始序列的特征单独缓存在 `data/features/resnet18/` 下，缓存记录数据包校验值、帧编号、预处理配置、权重校验值和提取环境。不同检索方向与 Nordland 测试段复用同一序列缓存。测试段只用该路段的查询与参考特征进行检索。

下面是本次使用的 CPU 版本和命令。`--device` 控制缓存缺失时的特征提取设备。需要独立重建缓存时可用 `--cache-dir` 指定另一个目录。

```powershell
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" "torchvision==0.29.2"
foreach ($experiment in 'GP1', 'GP2', 'GP3', 'NL1', 'NL2') {
    .venv\Scripts\python.exe -m trustvpr.benchmark --experiment $experiment --method resnet18 --device cpu
    if ($LASTEXITCODE -ne 0) { throw "$experiment ResNet18 运行失败" }
}
foreach ($experiment in 'NL1', 'NL2') {
    .venv\Scripts\python.exe -m trustvpr.benchmark --experiment $experiment --scope test --method resnet18 --device cpu
    if ($LASTEXITCODE -ne 0) { throw "$experiment 测试段 ResNet18 运行失败" }
}
```

## 运行预训练 DINOv2 ViT-S/14

使用 Meta 发布的 `facebook/dinov2-small`，固定权重版本 `150c8e7bb7cef2d30ec31b13a517af14840ee3f7`。在 `eval()` 与 `inference_mode()` 下运行冻结的模型，取最后一层归一化后的 384 维 CLS 特征。RGB 图像用双三次插值将短边缩放到 256，中心裁剪为 224 × 224，再按官方均值和标准差归一化。[模型与权重版本](https://huggingface.co/facebook/dinov2-small/tree/150c8e7bb7cef2d30ec31b13a517af14840ee3f7) · [预处理设置](https://huggingface.co/facebook/dinov2-small/blob/main/preprocessor_config.json)

权重和模型配置存入 `data/weights/dinov2-small/`，加载前核对 SHA-256。各原始序列的特征缓存到 `data/features/dinov2/`，全子集和测试段共用序列特征。测试时按既有划分切分查询和参考特征，再进行检索。

```powershell
.venv\Scripts\python.exe -m pip install "transformers==5.27.0"
foreach ($experiment in 'GP1', 'GP2', 'GP3', 'NL1', 'NL2') {
    .venv\Scripts\python.exe -m trustvpr.benchmark --experiment $experiment --method dinov2 --device cpu
    if ($LASTEXITCODE -ne 0) { throw "$experiment DINOv2 运行失败" }
}
foreach ($experiment in 'NL1', 'NL2') {
    .venv\Scripts\python.exe -m trustvpr.benchmark --experiment $experiment --scope test --method dinov2 --device cpu
    if ($LASTEXITCODE -ne 0) { throw "$experiment 测试段 DINOv2 运行失败" }
}
```

## 运行预训练 SALAD

使用作者发布的完整 SALAD v1.0.0 权重。模型以 DINOv2 ViT-B/14 为主干，在 GSV-Cities 上训练，输出 8,448 维地点描述子。按作者的评测脚本，将 RGB 图像双线性缩放至 322 × 322，随后按 ImageNet 均值和标准差归一化。主干和聚合器均冻结，并在评估模式和推理模式下运行。CUDA 提取使用官方评测的 FP16 自动混合精度，描述子以 float32 保存。[发布权重](https://github.com/serizba/salad/releases/tag/v1.0.0) · [官方评测脚本](https://github.com/serizba/salad/blob/418b0d82635ae5780e888cc031592e43e607d663/eval.py)

权重与固定版本的上游源码存入 `data/weights/salad/`，程序在加载前核对 SHA-256。五条原始序列的特征分别存入 `data/features/salad/`，NL1、NL2 及其测试段复用夏冬序列缓存。下列命令在缓存就绪后可直接用本地 CPU 复现检索。缓存缺失时，`--device auto` 会在可用时使用 CUDA，也可用 `--cache-dir` 指定新的提取目录。

```powershell
foreach ($experiment in 'GP1', 'GP2', 'GP3', 'NL1', 'NL2') {
    .venv\Scripts\python.exe -m trustvpr.benchmark --experiment $experiment --method salad --device auto --batch-size 24
    if ($LASTEXITCODE -ne 0) { throw "$experiment SALAD 运行失败" }
}
foreach ($experiment in 'NL1', 'NL2') {
    .venv\Scripts\python.exe -m trustvpr.benchmark --experiment $experiment --scope test --method salad --device auto --batch-size 24
    if ($LASTEXITCODE -ne 0) { throw "$experiment 测试段 SALAD 运行失败" }
}
```

Gardens Point 三条序列均包含 0–199 号帧。每个检索方向使用 200 张参考图和 200 张查询图。

## 输出

- 表中的逐查询 CSV 包含每条查询的同编号参考图、前 10 个候选及相似度、Top-1 帧偏差，以及各个 K 的命中标记。
- 每个 CSV 所在目录的 `metrics.json` 记录 Recall@1/5/10、命中次数、数据校验值、实验配置和运行环境。
- GP2 帧对齐抽查图（本地生成） 展示沿路线均匀抽取的 8 组同编号图像。

## Nordland-Part-2020

从 [Nordland-Part-2020 官方数据页](https://zenodo.org/records/4016653) 下载 `nordland-part-2020.zip`，放入 `data/`。程序直接读取 ZIP，并核对官方 MD5 `3127c5965bd4d1f3a1ef8ee49285fbb9`。夏冬各有 1,750 帧，按文件名中的原始帧编号逐一配对。以 ±2 帧作为 Recall@K 的匹配容差，沿用原论文使用过的定位半径之一。[原论文数据与评价设置](https://arxiv.org/pdf/2006.05700#page=4)

| 连续路段 | 原始帧编号（含两端） | 夏冬帧对数 |
| --- | ---: | ---: |
| 测试 | 251–590 | 340 |
| 测试与验证缓冲 | 591–615 | 25 |
| 验证 | 616–955 | 340 |
| 验证与训练缓冲 | 956–980 | 25 |
| 训练 | 981–2000 | 1,020 |

夏冬同编号归入同一段。对齐图显示路线后段有长时间停站，连续数百帧的站区画面近乎相同。将训练段放在路线后段，使这些画面归入同一划分，并保留两处各 25 帧的缓冲。扣除缓冲后的 1,700 对按训练、验证、测试精确分为 60/20/20。`full` 用全部 1,750 帧作查询和参考，用于描述无需拟合的基线表现。`test` 的查询和候选库均限制在 340 帧测试段，供后续学习方法公平比较。

```powershell
.venv\Scripts\python.exe -m trustvpr.nordland
if ($LASTEXITCODE -ne 0) { throw 'Nordland 数据检查失败' }
foreach ($scope in 'full', 'test') {
    foreach ($experiment in 'NL1', 'NL2') {
        foreach ($method in 'pixel', 'hog') {
            .venv\Scripts\python.exe -m trustvpr.benchmark --experiment $experiment --method $method --scope $scope
            if ($LASTEXITCODE -ne 0) { throw "$scope $experiment $method 运行失败" }
        }
    }
}
```

### 夏冬帧对齐与划分文件

官方 ZIP 的两条序列都包含原始帧号 251–2000，无缺号或重复编号。沿路线和划分边界抽查了 12 对同编号画面，桥轨、弯道、建筑和站区等可见结构相符，隧道内可辨认的细节较少。原始图像来源为 Sourav Garg 发布的 Nordland-Part-2020（CC BY 4.0）。[数据来源与许可](https://zenodo.org/records/4016653)

夏冬帧对齐抽查图（本地生成） · [逐帧划分清单](results/nordland/split_manifest.csv) · [划分与匹配协议 JSON](results/nordland/protocol.json)

## 五个场景的基线对比

各单元格依次为 Recall@1 / Recall@5 / Recall@10，链接指向对应的逐查询 CSV。查询数与参考库大小相同。

| 场景 | 参考 → 查询 | 查询数 | Pixel | HOG | ResNet18 | DINOv2 ViT-S/14 | SALAD |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| GP1 跨视角 | Day Right → Day Left | 200 | [40.00% / 65.50% / 73.50%](results/gp1_pixel/per_query.csv) | [42.00% / 68.00% / 75.50%](results/gp1_hog/per_query.csv) | [79.00% / 95.00% / 99.00%](results/gp1_resnet18/per_query.csv) | [80.50% / 99.50% / 100.00%](results/gp1_dinov2/per_query.csv) | [96.00% / 100.00% / 100.00%](results/gp1_salad/per_query.csv) |
| GP2 跨光照 | Day Right → Night Right | 200 | [2.00% / 11.00% / 20.50%](results/gp2_pixel/per_query.csv) | [52.00% / 75.00% / 84.50%](results/gp2_hog/per_query.csv) | [50.00% / 78.00% / 85.00%](results/gp2_resnet18/per_query.csv) | [72.50% / 93.00% / 97.00%](results/gp2_dinov2/per_query.csv) | [96.50% / 99.50% / 100.00%](results/gp2_salad/per_query.csv) |
| GP3 光照与视角联合变化 | Day Left → Night Right | 200 | [3.50% / 9.50% / 17.00%](results/gp3_pixel/per_query.csv) | [10.50% / 28.50% / 43.00%](results/gp3_hog/per_query.csv) | [32.00% / 62.00% / 77.50%](results/gp3_resnet18/per_query.csv) | [59.50% / 84.00% / 95.00%](results/gp3_dinov2/per_query.csv) | [86.00% / 100.00% / 100.00%](results/gp3_salad/per_query.csv) |
| NL1 全子集 | Summer → Winter | 1750 | [5.89% / 12.63% / 16.40%](results/nl1_pixel_full/per_query.csv) | [44.86% / 55.43% / 58.63%](results/nl1_hog_full/per_query.csv) | [6.46% / 16.80% / 23.31%](results/nl1_resnet18_full/per_query.csv) | [20.34% / 36.34% / 43.77%](results/nl1_dinov2_full/per_query.csv) | [62.97% / 66.40% / 68.46%](results/nl1_salad_full/per_query.csv) |
| NL2 全子集 | Winter → Summer | 1750 | [5.31% / 12.00% / 16.97%](results/nl2_pixel_full/per_query.csv) | [44.86% / 55.66% / 59.71%](results/nl2_hog_full/per_query.csv) | [6.34% / 12.86% / 17.89%](results/nl2_resnet18_full/per_query.csv) | [13.60% / 23.49% / 29.54%](results/nl2_dinov2_full/per_query.csv) | [60.69% / 63.60% / 65.14%](results/nl2_salad_full/per_query.csv) |
| NL1 测试段 | Summer → Winter | 340 | [14.71% / 27.35% / 33.82%](results/nl1_pixel_test/per_query.csv) | [80.29% / 92.06% / 96.76%](results/nl1_hog_test/per_query.csv) | [20.59% / 43.24% / 53.53%](results/nl1_resnet18_test/per_query.csv) | [41.76% / 67.06% / 76.47%](results/nl1_dinov2_test/per_query.csv) | [100.00% / 100.00% / 100.00%](results/nl1_salad_test/per_query.csv) |
| NL2 测试段 | Winter → Summer | 340 | [11.47% / 25.88% / 32.06%](results/nl2_pixel_test/per_query.csv) | [79.41% / 94.12% / 97.94%](results/nl2_hog_test/per_query.csv) | [15.00% / 35.88% / 46.18%](results/nl2_resnet18_test/per_query.csv) | [35.00% / 61.47% / 76.18%](results/nl2_dinov2_test/per_query.csv) | [98.53% / 100.00% / 100.00%](results/nl2_salad_test/per_query.csv) |

Nordland 全子集包含长时间停站和低照度隧道，两种评测范围的参考库大小也不同。后续学习方法在同一测试段和候选库下使用测试段行作为对照。

## DINOv2 轻量度量学习

复用冻结 DINOv2 的 384 维 CLS 缓存。对比原始描述子、训练段拟合的 PCA-128 和 `384 → 256 → 128` 投影 MLP。MLP 采用 GELU、输出 L2 归一化和欧氏 Triplet Loss。训练只使用 Nordland 的 981–2000 号帧，616–955 号帧用于选检查点，251–590 号测试段和 Gardens Point 三组外测使用固定的已选检查点。检索仍采用相同参考库及 ±2 帧容差。[PyTorch TripletMarginLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.TripletMarginLoss.html)

跨季节同帧编号作为正样本。负样本从另一季节中选取，要求至少相隔 10 帧，并排除锚点和负样本都处在 1285–1799 号停站区间内的组合。每个锚点从符合条件且冻结特征余弦相似度最高的 20 个候选中随机抽一个。PCA 与 MLP 使用相同的训练帧。MLP 运行 42、123、2026 三个随机种子，在两个方向的验证 Recall@1 均值上选检查点，平局依次看 Recall@5、Recall@10 和更早轮次，耐心值为 6 轮。

表中数值依次为 Recall@1 / Recall@5 / Recall@10，单位为百分比。Triplet MLP 报告三次运行的均值 ± 样本标准差，标准差单位为百分点。

| 评测 | 原始 DINOv2（384 维） | PCA（128 维） | Triplet MLP（128 维） |
| --- | --- | --- | --- |
| NL1 独立测试段 | 41.76 / 67.06 / 76.47 | 46.18 / 72.94 / 82.94 | 34.51 ± 2.78 / 59.41 ± 5.51 / 72.45 ± 6.07 |
| NL2 独立测试段 | 35.00 / 61.47 / 76.18 | 32.06 / 57.35 / 70.29 | 36.57 ± 4.41 / 66.27 ± 2.13 / 78.82 ± 2.33 |
| GP1 外测 | 80.50 / 99.50 / 100.00 | 77.00 / 99.50 / 100.00 | 67.83 ± 3.51 / 93.17 ± 1.61 / 97.83 ± 0.58 |
| GP2 外测 | 72.50 / 93.00 / 97.00 | 68.50 / 93.00 / 95.00 | 34.50 ± 2.78 / 62.33 ± 4.37 / 72.33 ± 2.75 |
| GP3 外测 | 59.50 / 84.00 / 95.00 | 56.50 / 85.00 / 94.00 | 30.17 ± 2.02 / 58.00 ± 1.00 / 71.50 ± 2.65 |

PCA 将描述子压到原维数的三分之一，在 NL1 提高 Recall@1，但在 NL2 与三个外测场景下降。Triplet MLP 在 NL2 的 Recall@1 均值小幅提升，种子间波动大于提升幅度，且在 NL1 和外测均下降。这组设置未显示稳定的跨方向或跨数据集收益。

本次用本地 CPU 训练。复现前先生成上述 DINOv2 缓存，scikit-learn 使用 1.9.0。

```powershell
.venv\Scripts\python.exe -m pip install "scikit-learn==1.9.0"
$env:OPENBLAS_NUM_THREADS = '2'
.venv\Scripts\python.exe -m trustvpr.metric_learning
```

模型保存在 `data/models/metric_learning/`。[汇总 CSV](results/metric_learning/summary.csv) · [逐次结果与逐查询路径](results/metric_learning/per_run_metrics.csv) · [训练日志](results/metric_learning/training_history.csv) · [实验与模型选择协议](results/metric_learning/protocol.json)

## 检索置信度估计

固定未加投影的 DINOv2 ViT-S/14 缓存和余弦检索。使用 Top-1 帧偏差不超过 2 帧作为正确标签。比较最大相似度、Top-1 与 Top-2 相似度之差，以及由 7 个检索统计量训练的逻辑回归。额外统计量包括首位候选与最高非近邻相似度之差、Top-10 相似度均值与标准差、归一化熵，以及首位候选 ±2 帧内的 Top-10 候选比例。帧真值只用于生成标签和评价。

Nordland 的训练、验证和测试分别在各自的参考库内检索。标准化和逻辑回归参数只在 2,040 条训练查询上拟合。用 680 条验证查询比较 `C ∈ {0.01, 0.1, 1, 10, 100}`，按 NL1 与 NL2 的平均 AUROC 选中 `C = 0.01`。参数固定后，分别评价 Nordland 的两组测试段和 Gardens Point 的三组外测，每组独立报告。

| 场景 | 最大相似度 AUROC | Top-1 / Top-2 分差 AUROC | 逻辑回归 AUROC |
| --- | ---: | ---: | ---: |
| NL1 测试段 | 0.647 | 0.609 | **0.725** |
| NL2 测试段 | 0.672 | 0.607 | **0.673** |
| GP1 外测 | 0.613 | **0.644** | 0.416 |
| GP2 外测 | **0.643** | 0.555 | 0.441 |
| GP3 外测 | 0.557 | **0.588** | 0.468 |

风险是已接受查询中的错误比例，覆盖率是已接受查询占全部查询的比例。风险–覆盖率曲线以置信度阈值接受查询，同分一起纳入。NL1 的逻辑回归 AUROC 和 AURC 均优于两条简单基线。NL2 的逻辑回归 AUROC 与最大相似度接近，最大相似度的 AURC 更低。逻辑回归在 Gardens Point 三组的 AUROC 均低于 0.5，这一设定的置信排序未迁移到外部数据集。

```powershell
.venv\Scripts\python.exe -m pip install "scikit-learn==1.9.0" "matplotlib==3.10.8"
$env:OPENBLAS_NUM_THREADS = '2'
.venv\Scripts\python.exe -m trustvpr.confidence --encoder dinov2
```

[逐查询置信度 CSV](results/confidence/dinov2/per_query.csv) · [AUROC 和 AURC](results/confidence/dinov2/auroc.csv) · [风险–覆盖率图](results/confidence/dinov2/risk_coverage.png) · [曲线数据](results/confidence/dinov2/risk_coverage.csv) · [验证选择](results/confidence/dinov2/validation.csv) · [协议](results/confidence/dinov2/protocol.json)

## ResNet18 与 SALAD 两阶段自适应推理

每次查询先在线运行冻结的 ResNet18。置信度低于阈值时运行冻结的 SALAD，返回 SALAD 的 Top-1。保留全程 ResNet18 和全程 SALAD 两条基线，命中沿用 ±2 帧容差。逻辑回归以 ResNet18 的检索统计为输入，在 Nordland 训练段拟合，并在验证段选择正则强度。

最大相似度、Top-1 与 Top-2 分差、逻辑回归各有一个全局阈值。将 NL1、NL2 验证段的 680 条查询合在一起，使各门控的 SALAD 调用率尽量接近 50%。在 NL1、NL2 独立测试段和 GP1–GP3 外测保持阈值固定。随机对照以种子 42 在每个场景均匀无放回抽样，与对应门控的实际 SALAD 调用次数逐一匹配。

三种阈值依次为 0.84257805、0.00493133、0.05157598，验证段均回退 340 次。下表按查询合并各数据集的结果，数值依次为 Recall@1（%）、SALAD 调用率（%）和平均延迟（ms）。逐场景结果见汇总 CSV。

| 策略 | Nordland 测试段（680 条） | Gardens Point 外测（600 条） |
| --- | ---: | ---: |
| 全程 ResNet18 | 17.79 / 0.00 / 16.48 | 53.67 / 0.00 / 13.24 |
| 全程 SALAD | 99.26 / 100.00 / 23.86 | 92.83 / 100.00 / 21.68 |
| 最大相似度 | 77.21 / 69.85 / 29.63 | 87.33 / 66.00 / 23.55 |
| 随机（匹配最大相似度） | 75.29 / 69.85 / 29.57 | 86.67 / 66.00 / 24.70 |
| Top-1 / Top-2 分差 | 59.85 / 49.71 / 24.70 | 72.50 / 36.17 / 19.48 |
| 随机（匹配分差） | 58.82 / 49.71 / 23.81 | 69.33 / 36.17 / 16.78 |
| 逻辑回归 | 77.50 / 68.97 / 30.76 | 85.83 / 57.67 / 26.59 |
| 随机（匹配逻辑回归） | 73.38 / 68.97 / 28.49 | 82.67 / 57.67 / 22.71 |

逻辑回归在 Nordland 和 Gardens Point 分别比同调用率的随机对照高 4.12 和 3.17 个百分点。固定阈值在外测场景间的调用率差异明显，例如逻辑回归从 GP1 的 2% 升到 GP3 的 89%。Nordland 的三种门控均增加了相对全程 SALAD 的实测平均延迟。GP 外测中，分差门控平均少用 2.20 ms，Recall@1 低 20.33 个百分点。延迟来自单次 T4 运行，随机对照使用一个种子。

单张延迟在 Colab 的 NVIDIA T4 上测量，计时两端同步 CUDA，计入内存中压缩图像的解码、预处理、设备传输、模型前向、余弦检索和路由。每条策略重新运行查询模型，SALAD 仅在回退或者全程 SALAD 基线中执行。全程 SALAD 基线直接运行 SALAD。参考库建库、ZIP 读取、模型加载和预热单独排除。汇总 CSV 给出平均、P50 和 P95 延迟。[PyTorch CUDA 同步文档](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.synchronize.html)

已有 ResNet18 序列缓存时，可从项目根目录复现。默认设备为 CUDA，使用 CPU 时传入 `--device cpu`。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.confidence --encoder resnet18
.venv\Scripts\python.exe -m trustvpr.adaptive --device cuda
```

[逐查询路由 CSV](results/adaptive/per_query.csv) · [各场景 Recall@1、调用率与延迟](results/adaptive/summary.csv) · [固定阈值及验证调用率](results/adaptive/thresholds.csv) · [逐查询验证分数](results/adaptive/validation_scores.csv) · [实验协议与离线建库耗时](results/adaptive/protocol.json)

### SALAD 目标调用率扫描

以 10 个百分点为步长扫描 10% 到 90%。对每个门控，用合并后的 NL1 和 NL2 验证段确定 9 个阈值。NL1、NL2 测试段和 GP1–GP3 外测使用固定阈值。每个场景为每个门控生成一条固定随机排列，各档按实际调用数截取排列前缀，与该档门控严格匹配 SALAD 调用数。

同一张图在同一门控下最多有两个执行分支。每个出现的分支用能触发它的一个固定阈值实际运行一次，其他触发相同分支的档位复用该次计时和检索结果。查询顺序和同一查询内的分支执行顺序随机打散，两个随机路由分支及全程 ResNet18、全程 SALAD 各自实测。每次测量仍包含单张解码、预处理、前向、余弦检索和路由。档位延迟由它选中的实测分支样本汇总，曲线各点因样本复用而相关。

图用测试时实际调用率和平均延迟作横轴。汇总按场景及数据集分别给出 Recall@1、调用率、平均/P50/P95 延迟、相对全程 SALAD 的精度损失和延迟差。使用同次实测的全程 SALAD 作为比较基准。

全程 SALAD 在 Nordland 测试段达到 99.26% Recall@1，平均 25.30 ms。在 Gardens Point 外测达到 92.83%，平均 22.17 ms。下表按数据集合并查询，列出比全程 SALAD 更快的验证目标档位，以及这些档位中 Recall@1 最高的一档。

| 评测 | 门控 | 更快的验证目标档 | 最高 Recall@1 的加速档 | Recall@1 | Recall@1 损失（百分点） | 平均节省（ms） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Nordland 测试段 | 最大相似度 | 10%、20% | 20% | 52.94% | 46.32 | 2.05 |
| Nordland 测试段 | 分差 | 10%–40% | 40% | 51.91% | 47.35 | 2.08 |
| Nordland 测试段 | 逻辑回归 | 10%、20% | 20% | 52.79% | 46.47 | 2.26 |
| Gardens Point 外测 | 最大相似度 | 10% | 10% | 83.33% | 9.50 | 0.55 |
| Gardens Point 外测 | 分差 | 10%–60% | 60% | 76.00% | 16.83 | 0.75 |
| Gardens Point 外测 | 逻辑回归 | 10%、20% | 20% | 83.67% | 9.17 | 0.32 |

场景之间也有差异。GP1 的分差 70% 档平均少用 0.97 ms，Recall@1 下降 6.50 个百分点。GP2 和 GP3 的最大相似度、逻辑回归在所有档位的平均延迟都高于全程 SALAD。延迟来自一次 T4 运行。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.adaptive_sweep --device cuda
.venv\Scripts\python.exe -m trustvpr.adaptive_sweep --plots-only
```

[扫描汇总 CSV](results/adaptive_sweep/summary.csv) · [验证阈值](results/adaptive_sweep/thresholds.csv) · [Recall@1–调用率](results/adaptive_sweep/recall_vs_call_rate.png) · [Recall@1–实测延迟](results/adaptive_sweep/recall_vs_latency.png) · [实测分支样本](results/adaptive_sweep/path_samples.csv) · [协议](results/adaptive_sweep/protocol.json)

### ResNet18 与 DINOv2 ViT-S/14 级联对比

分别以冻结的 ResNet18 和 DINOv2 ViT-S/14 作为第一阶段，SALAD 仍为第二阶段。DINOv2 使用最后一层归一化的 CLS 特征，逻辑回归门控读取用对应编码器在 Nordland 拟合的模型。沿用 ±2 帧容差、10%–90% 验证目标档位及独立测试和外测。每个编码器、门控及档位仅在 Nordland 验证段定阈值。同调用率的随机对照使用同一场景、门控下的随机排列前缀，分别匹配各级联的实际 SALAD 调用数。

两种级联在同一台 T4 上按查询交错执行，共用 SALAD 权重、参考库和全程 SALAD 对照。ResNet18 和 DINOv2 第一阶段使用 FP32，SALAD 启用 FP16 自动混合精度。两种模型均重新编码实际查询。相同查询、编码器和门控走同一分支的档位复用实测样本。

配对 CSV 按相同验证目标档位列出两边的实际调用率、Recall@1、平均延迟及与全程 SALAD 的差异。实际调用率和平均延迟曲线另行比较，避免把相同验证目标解读成相同的测试成本。

全程 SALAD 在 Nordland 测试段达到 99.26% Recall@1 和 24.69 ms，在 Gardens Point 外测达到 92.83% 和 21.39 ms。下表在各级联测得比全程 SALAD 更快的档位中，列出 Recall@1 最高的一档。

| 评测 | 第一阶段 | 门控及验证目标 | 实际调用率 | Recall@1 | 平均延迟（ms） | Recall@1 损失（百分点） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Nordland 测试段 | ResNet18 | 分差 50% | 49.71% | 59.85% | 24.42 | 39.41 |
| Nordland 测试段 | DINOv2 | 分差 10% | 6.62% | 43.68% | 23.62 | 55.59 |
| Gardens Point 外测 | ResNet18 | 最大相似度 10% | 52.50% | 83.33% | 21.26 | 9.50 |
| Gardens Point 外测 | DINOv2 | 分差 20% | 6.83% | 71.67% | 21.08 | 21.17 |

单跑 DINOv2 在 Nordland 和 Gardens Point 分别达到 38.38% 和 70.83% Recall@1，平均延迟为 21.67 ms 和 19.30 ms。单跑 ResNet18 的平均延迟为 15.09 ms 和 11.95 ms，留给第二阶段的时间更多。两组汇总的最快约束下最高 Recall@1 都由 ResNet18 级联取得。GP3 外测有不同结果，DINOv2 分差 20% 档在 19.36 ms 达到 61.50%，比该场景的最佳 ResNet18 加速档高 5.50 个百分点，也比全程 SALAD 平均快 0.29 ms。延迟差来自单次交错实测，同一执行分支的样本在不同档位复用。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.cascade_compare --device cuda
```

[两种级联配对 CSV](results/cascade_compare/comparison.csv) · [完整汇总与随机对照](results/cascade_compare/summary.csv) · [Recall@1–调用率](results/cascade_compare/recall_vs_call_rate.png) · [Recall@1–实测延迟](results/cascade_compare/recall_vs_latency.png) · [验证阈值](results/cascade_compare/thresholds.csv) · [在线计时样本](results/cascade_compare/path_samples.csv) · [实验协议](results/cascade_compare/protocol.json)

### GP3 固定阈值多轮复测

复测 DINOv2 分差 20% 档（阈值 0.0018219947814941406）、ResNet18 分差 50% 档（阈值 0.004931330680847168）和全程 SALAD。两个阈值都从上次保存的 Nordland 验证结果读取。沿用 GP3 的 Day Left 参考库、Night Right 查询及 ±2 帧容差。

在同一台 T4 上跑 12 轮，每轮对同样的 200 张查询重新执行三种策略。逐轮打乱查询顺序，并轮换三种策略的执行顺序，使六种排列在所有轮合计中等频出现。每轮预热在计时之外。汇总按策略给出 Recall@1、实际 SALAD 调用率及平均/P50/P95 延迟。平均延迟使用同轮配对差比较，并报告更快的轮数和按轮计算的 95% t 区间。区间描述同一设备、同一查询集和本次会话内的波动。

| 策略 | Recall@1 | SALAD 调用率 | 平均（ms） | P50（ms） | P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINOv2 分差 20% | 61.50% | 8.00% | 19.48 | 15.45 | 40.29 |
| ResNet18 分差 50% | 56.00% | 39.00% | 18.10 | 9.89 | 38.66 |
| 全程 SALAD | 86.00% | 100.00% | 20.14 | 17.34 | 33.72 |

三种策略的逐查询结果在 12 轮中一致。DINOv2 在 9 轮中快于全程 SALAD，平均快 0.66 ms，配对 95% 区间为快 0.25–1.07 ms。上次观察到的 0.29 ms 落在区间内。本次的平均加速可以复现，逐轮差值从快 1.77 ms 到慢 0.30 ms，P95 延迟也比全程 SALAD 高 6.57 ms。ResNet18 12 轮都快于全程 SALAD，平均快 2.04 ms，Recall@1 比 DINOv2 低 5.50 个百分点。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.gp3_retest --device cuda
```

[总体汇总](results/gp3_retest/summary.csv) · [逐轮指标](results/gp3_retest/per_round.csv) · [逐轮配对差](results/gp3_retest/paired_rounds.csv) · [配对延迟区间](results/gp3_retest/latency_deltas.csv) · [逐查询实测](results/gp3_retest/per_query.csv) · [实验协议](results/gp3_retest/protocol.json)

### GP3 的阶段耗时与尾延迟

沿用两个已保存的门控阈值、每轮 200 张 GP3 查询、12 轮均衡交错顺序及同一 T4 会话内的全程 SALAD 对照。每次请求分别记录图像解码、第一阶段检索、SALAD 检索和剩余路由及同步耗时。模型检索阶段包含该模型的预处理、设备传输、前向和余弦检索。阶段间沿用原流程的 GPU 取值，计时器只增加 CPU 时间戳。计时仍以完整的单张查询为单位。

分组汇总分别报告每个阶段和总延迟的均值、P50、P95。阶段均值可相加，阶段分位数各自描述所在阶段的分布。长尾统计按每种策略的总延迟取最慢 5%，并按同轮同查询配对全程 SALAD 的计时。

| 策略与路径 | 请求数 | 平均解码（ms） | 平均第一阶段（ms） | 平均 SALAD（ms） | 总平均（ms） | 总 P50（ms） | 总 P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv2 未回退 | 2208 | 1.77 | 15.43 | 0.00 | 17.25 | 14.57 | 34.43 |
| DINOv2 回退 | 192 | 1.81 | 15.05 | 17.48 | 34.40 | 29.56 | 52.98 |
| ResNet18 未回退 | 1464 | 1.80 | 8.98 | 0.00 | 10.84 | 8.83 | 28.95 |
| ResNet18 回退 | 936 | 1.78 | 8.86 | 17.49 | 28.19 | 23.75 | 49.99 |
| 全程 SALAD | 2400 | 1.78 | 0.00 | 17.64 | 19.47 | 16.62 | 35.79 |

分段实测中，DINOv2 级联的整体 P95 为 41.13 ms，比全程 SALAD 高 5.34 ms。上次 6.57 ms 的差距中，DINOv2 最慢 120 次有 100 次未回退，本次对应 103 次。这 103 次请求的第一阶段平均耗时 53.65 ms、解码平均 3.41 ms，80 次配对的全程 SALAD 请求也超过其自身 P95。两种策略在这些测量上同时出现长尾。另有 17 次回退进入最慢 120 次，平均 78.34 ms。把实测的 SALAD 阶段从每条原始计时中逐条扣除，DINOv2 的 P95 回算为 34.38 ms，说明少量串行回退也足以推高整体 P95。这个回算使用原有计时样本。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.gp3_profile --device cuda
```

[分回退状态的阶段汇总](results/gp3_profile/summary_by_route.csv) · [最慢 5% 的阶段构成](results/gp3_profile/tail_breakdown.csv) · [逐查询分阶段计时](results/gp3_profile/per_query.csv) · [逐轮汇总](results/gp3_profile/per_round.csv) · [实验协议](results/gp3_profile/protocol.json)

### GP3 第一阶段的主机与 CUDA 计时

固定 DINOv2 的原分差阈值，在同一 T4 会话内与全程 SALAD 交错跑 12 轮，每轮 200 张图。记录解码、CPU 预处理、CPU 到 GPU 传输、前向调用、余弦检索及结果读回的墙钟。另用同一 CUDA 流上的 Event 记录传输、前向和余弦检索的设备时间跨度。前向墙钟在模型调用返回时结束，读回墙钟包含等待此前提交的 GPU 工作。两个时钟描述可以重叠的区间。CUDA Event 可包含设备活动之间的间隔。[NVIDIA CUDA Event 文档](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)

主实验中，按未回退查询的第一阶段墙钟选取最慢 5% 和中间 5%，对照同轮同图的直接 SALAD。独立抽样通过 PyTorch Profiler 将 DINOv2 前向调用和 CUDA 内核关联，统计实际内核活动的时间并集与其间空隙。Profiler 抽样与主实验分别汇报。[PyTorch Profiler 文档](https://docs.pytorch.org/docs/2.15/profiler.html)

| 阶段 | DINOv2 墙钟 P50 / P95（ms） | DINOv2 CUDA Event P50 / P95（ms） | 直接 SALAD 墙钟 P50 / P95（ms） | 直接 SALAD CUDA Event P50 / P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| CPU 预处理 | 4.88 / 19.70 | — | 3.58 / 9.33 | — |
| CPU 到 GPU 传输 | 0.28 / 0.32 | 0.26 / 0.30 | 0.42 / 0.48 | 0.41 / 0.46 |
| 前向调用与提交 | 7.03 / 13.59 | 7.08 / 13.78 | 10.55 / 21.17 | 10.66 / 21.23 |
| 余弦检索与 Top-k 提交 | 0.23 / 0.30 | 0.26 / 0.35 | 0.14 / 0.19 | 0.11 / 0.23 |
| 结果读回 | 0.06 / 0.09 | — | 0.03 / 0.05 | — |

DINOv2 未回退的最慢 5% 中，预处理中位数从中间组的 4.83 ms 升到 34.14 ms，前向 Event 中位数从 7.10 ms 升到 17.22 ms。配对的直接 SALAD 在同批查询中也出现预处理长尾，中位数从 3.56 ms 升到 30.36 ms。传输、余弦检索和读回的 P95 均小于 0.5 ms。

独立 Profiler 记录覆盖 80 次 DINOv2 前向，每次关联 200 个 GPU 内核。前向 CUDA Event 最慢的 10 次中，已关联内核之间空隙的中位数为 24.79 ms，中间 10 次为 5.06 ms。对应的内核活动中位数分别为 4.76 和 7.82 ms。最慢组的前向提交墙钟中位数为 31.31 ms，提交线程实际占用 CPU 的中位数为 16.95 ms。证据将长尾定位到主机预处理与内核之间的等待，测量粒度止于阶段和内核之间的空隙。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.gp3_cuda
```

[分阶段 P50/P95](results/gp3_cuda/stage_summary.csv) · [尾部与中间查询对照](results/gp3_cuda/tail_comparison.csv) · [CUDA 内核活动抽样](results/gp3_cuda/kernel_activity.csv) · [逐查询墙钟与事件](results/gp3_cuda/per_query.csv) · [实验协议](results/gp3_cuda/protocol.json)

### GP3 独立 CPU 线程单张预取

冻结原 DINOv2 分差阈值。工作线程只处理下一张图的解码和 DINOv2 CPU 预处理，主线程执行设备传输、模型、检索和路由。触发 SALAD 时复用已解码图像。原版 DINOv2 和全程 SALAD 使用相同的一张待处理队列，等主线程服务时再解码和预处理。

在同一台 T4 上交错执行 12 轮。每轮打乱 200 张 GP3 查询并分成每组 10 张的短块。三个策略在块内处理相同的图像顺序，六种策略顺序在全部块内均衡出现。首张在块开始时提交，下一张在当前张开始服务时提交。端到端延迟从提交到完成，含排队、预取的剩余等待和同步推理。独立汇报从开始服务到完成的延迟，以及计入启动和收尾的每张平均块耗时。

| 策略 | Recall@1 | SALAD 调用率 | 端到端平均（ms） | P50（ms） | P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 DINOv2 级联 | 61.50% | 8.00% | 30.58 | 27.26 | 45.89 |
| DINOv2 单张预取 | 61.50% | 8.00% | 27.00 | 21.57 | 47.13 |
| 全程 SALAD | 86.00% | 100.00% | 33.79 | 33.82 | 44.17 |

单张预取的平均端到端延迟在 12 轮均低于原版，合并后少 3.58 ms。合并 P95 升高 1.24 ms。逐轮配对的 P95 差值（预取减原版）平均为 −2.17 ms，95% 区间为 [−4.56, 0.21] ms。主线程接手时已有 74.1% 的预取结果就绪，剩余等待的 P95 为 7.25 ms。主线程从开始服务到完成的合并 P95 从 28.54 ms 降到 26.38 ms。该会话内的平均服务有所改善，含排队的长尾在各轮间仍有波动。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.gp3_prefetch --device cuda
```

[总体汇总](results/gp3_prefetch/summary.csv) · [逐轮指标](results/gp3_prefetch/per_round.csv) · [逐轮配对差和区间](results/gp3_prefetch/paired_intervals.csv) · [逐查询等待和延迟](results/gp3_prefetch/per_query.csv) · [实验协议](results/gp3_prefetch/protocol.json)

### GP3 固定到达间隔回放

固定 DINOv2 的原分差阈值，回放间隔为 40 ms（25 次/秒）和 18 ms（55.56 次/秒）。18 ms 接近上次块实验中三种策略里最高的每张平均耗时 17.79 ms。同一 T4 会话共跑 6 轮。每轮内各负载及策略共用相同的 200 张帧顺序，三种策略的运行顺序轮换。每次完整回放开始时队列为空，中途保留积压直到所有请求处理完毕。

查询按固定时钟到达，独立于上一张是否完成。预取线程最多处理下一张图，而且须等该图到达后才开始。排队时间从预定到达算到主线程接手，端到端延迟从预定到达算到同步推理结束。回放使用内存中的压缩图像，计入在线解码、预处理、传输和推理。

| 到达间隔 | 策略 | 排队 P50 / P95（ms） | 端到端 P50 / P95（ms） |
| --- | --- | ---: | ---: |
| 40 ms | 原版 DINOv2 | 0.11 / 0.50 | 18.87 / 39.16 |
| 40 ms | DINOv2 单张预取 | 0.31 / 2.38 | 18.82 / 37.90 |
| 40 ms | 全程 SALAD | 0.11 / 0.22 | 20.80 / 25.52 |
| 18 ms | 原版 DINOv2 | 9.77 / 342.00 | 27.85 / 359.99 |
| 18 ms | DINOv2 单张预取 | 0.30 / 48.56 | 13.89 / 74.64 |
| 18 ms | 全程 SALAD | 0.09 / 148.84 | 16.63 / 166.83 |

40 ms 档的端到端 P95 相差 1.26 ms，逐轮配对差（预取减原版）的 95% 区间为 [−4.21, 3.33] ms。18 ms 档的合并端到端 P95 从 359.99 ms 降到 74.64 ms，同时排队 P95 从 342.00 ms 降到 48.56 ms。平均主线程服务时间占到达间隔的比例从 94.1% 降到 83.5%，符合积压减少的观察。这一档的收益随轮次波动，预取在 6 轮中有 4 轮端到端 P95 更低，逐轮配对差的 95% 区间为 [−367.94, 31.47] ms。预测与回退决定在各次回放中一致。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.gp3_open_loop --device cuda
```

[分负载汇总](results/gp3_open_loop/summary.csv) · [逐轮统计](results/gp3_open_loop/per_round.csv) · [配对延迟差及区间](results/gp3_open_loop/paired_intervals.csv) · [逐查询到达和完成时间](results/gp3_open_loop/per_query.csv) · [实验协议](results/gp3_open_loop/protocol.json)

### GP3 六档到达负载扫描

在同一台 T4 上重测 18、20、22、25、30、40 ms 六档，每档六轮。各轮包含原版 DINOv2、单张预取和全程 SALAD，仍沿用原分差阈值和固定到达时钟。每轮各档和各策略共用一套 200 张查询的顺序。六轮内均衡轮换负载及策略顺序，每次回放完整排空队列。

按档合并查询绘制排队和端到端延迟 P95。另以同轮的预取 P95 减原版 P95，给出平均配对差和逐档 95% t 区间。区间上界低于零的档位记为在本次会话中稳定降低该指标。排队与端到端分别判断，区间逐档计算。合并分位数与逐轮分位数差的平均值分别报告。

| 到达间隔（ms） | 排队 P95，原版 / 预取 / 全程 SALAD（ms） | 端到端 P95，原版 / 预取 / 全程 SALAD（ms） | 预取端到端 P95 更低的轮数 |
| ---: | ---: | ---: | ---: |
| 40 | 55.54 / 2.44 / 0.20 | 95.52 / 37.29 / 25.03 | 3/6 |
| 30 | 4.75 / 4.26 / 0.21 | 34.77 / 33.83 / 22.95 | 4/6 |
| 25 | 11.70 / 7.76 / 0.19 | 36.74 / 32.75 / 20.44 | 3/6 |
| 22 | 10.92 / 38.69 / 13.22 | 32.91 / 60.68 / 35.20 | 1/6 |
| 20 | 115.74 / 79.14 / 63.54 | 135.72 / 99.25 / 83.62 | 4/6 |
| 18 | 225.49 / 103.66 / 323.70 | 243.47 / 125.37 / 341.69 | 1/6 |

六档的排队和端到端 P95 配对区间均跨零。20 ms 档在六轮中的四轮降低了端到端 P95，配对区间为 [−119.89, 49.69] ms。18 ms 档合并 P95 降幅更大，逐轮只有一轮改善。40 ms 档原版有一轮端到端 P95 达到 546.49 ms，其余五轮在 36.45–37.30 ms。25 ms 档的端到端均值在六轮中都下降，平均少 2.54 ms，95% 区间为 [−4.89, −0.19] ms。这一档的 P95 区间仍跨零。两种 DINOv2 的预测和调用决定逐查询一致。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:XFORMERS_DISABLED = '1'
.venv\Scripts\python.exe -m trustvpr.gp3_load_sweep --device cuda
```

[排队和端到端 P95 曲线](results/gp3_load_sweep/p95_vs_load.png) · [配对 P95 差值图](results/gp3_load_sweep/prefetch_p95_effect.png) · [六档汇总](results/gp3_load_sweep/summary.csv) · [稳定性判断](results/gp3_load_sweep/stability.csv) · [逐轮统计](results/gp3_load_sweep/per_round.csv) · [逐查询回放记录](results/gp3_load_sweep/per_query.csv) · [实验协议](results/gp3_load_sweep/protocol.json)

### GP3 三档跨 T4 会话复测

18、20、22 ms 三档在三个独立 T4 会话各测六轮。每轮 200 张图，沿用原分差阈值和固定到达时钟。会话间复用各轮的帧排列，每个会话遍历六种负载顺序和六种策略执行顺序。全部测量轮参与统计，其中包括运行出现卡顿或排队积压的轮次。另记录每轮最长服务、最长排队和最大积压量。

先在每个会话内合并查询计算 P95，并用同轮的预取 P95 减原版或全程 SALAD 的 P95，求六轮配对均值和 95% t 区间。跨会话将三个会话的配对均值等权汇总，以会话为独立单位计算区间。三个会话的均值都下降且跨会话区间上界小于零，才记为该指标跨会话复现。

| 到达间隔 | 排队 P95 跨会话差及 95% 区间（ms） | 端到端 P95 跨会话差及 95% 区间（ms） | 端到端配对均值下降的会话 |
| ---: | ---: | ---: | ---: |
| 22 ms | −91.99 [−343.41, 159.44] | −92.04 [−343.41, 159.33] | 3/3 |
| 20 ms | +42.95 [−22.37, 108.27] | +44.03 [−23.40, 111.46] | 0/3 |
| 18 ms | +102.42 [−150.95, 355.79] | +100.13 [−157.19, 357.45] | 0/3 |

全部 32,400 条请求参与统计。22 ms 的横向比较中，预取对原版的端到端 P95 配对均值在 T4-A、T4-B 和 T4-C 分别为 −206.06、−57.16 和 −12.91 ms，改善方向一致，幅度差距较大。T4-A 的 22 ms 第 1 轮，原版最长端到端延迟为 1,378.04 ms，到达时最多有 62 条更早请求尚未完成。三档的跨会话区间均跨零。20 ms 和 18 ms 的三个会话均值均上升。两种 DINOv2 的 Recall@1 和实际 SALAD 调用率分别保持在 61.50% 和 8.00%。

在三个新 T4 会话中分别运行下列命令，依次使用 T4-A、T4-B、T4-C 三个标签。

```bash
OPENBLAS_NUM_THREADS=2 XFORMERS_DISABLED=1 python -m trustvpr.gp3_session_retest --session T4-A
```

取回三个会话的结果目录，在项目根目录运行 `python -m trustvpr.gp3_session_report` 生成汇总。

[各会话汇总](results/gp3_session_retest/session_summary.csv) · [逐轮配对差](results/gp3_session_retest/paired_round_deltas.csv) · [会话内区间](results/gp3_session_retest/session_intervals.csv) · [跨会话区间](results/gp3_session_retest/cross_session_intervals.csv) · [卡顿和积压记录](results/gp3_session_retest/stall_diagnostics.csv) · [跨会话 P95 图](results/gp3_session_retest/cross_session_p95.png)

### GP3 22 ms 复测与逐一留出会话分析

新增 T4-D、T4-E、T4-F 三个独立会话，仅运行 22 ms。T4-A 至 C 来自前次三档交错实验，仅取其中的 22 ms 记录。两批的负载顺序不同，跨批差异可能包含负载顺序影响。固定分差阈值 0.0018219947814941406，严格小于阈值时回退。每个会话 6 轮，每轮 3 条 200 帧回放流，覆盖全部 6 种策略顺序。全部 21,600 条记录参与主分析，保留卡顿和积压。

每轮先算各策略 P95，再算单张预取减去对照的差。按会话内 6 轮平均，再对会话等权平均。下表单位为 ms，负值代表预取较快，括号内为会话均值的双侧 95% t 区间。逐一留出的样本互相重叠，仅用于检查敏感性。

| 相对原版 DINOv2 | 排队 P95 差 | 端到端 P95 差 |
| --- | ---: | ---: |
| 全部会话 | −52.05 [−134.31, 30.20] | −52.08 [−134.34, 30.18] |
| 留出 T4-A | −21.25 [−50.77, 8.26] | −21.29 [−50.88, 8.30] |
| 留出 T4-B | −51.06 [−159.82, 57.70] | −51.07 [−159.83, 57.69] |
| 留出 T4-C | −59.88 [−165.39, 45.62] | −59.92 [−165.42, 45.59] |
| 留出 T4-D | −56.10 [−164.04, 51.83] | −56.14 [−164.08, 51.80] |
| 留出 T4-E | −63.29 [−165.17, 38.60] | −63.32 [−165.21, 38.56] |
| 留出 T4-F | −60.73 [−165.47, 44.01] | −60.76 [−165.50, 43.97] |

两个指标均有 5/6 个会话和 23/36 轮改善。T4-A 第一轮原版端到端 P95 为 1,338.71 ms，预取为 33.65 ms，单轮差除以 36 后贡献 −36.25 ms。整个 T4-A 占六会话端到端净差总和的 65.9%。留出 A 重新等权后，平均降幅缩小 59.1%。新增 D、E、F 的端到端差分别为 −31.81、+4.11、−8.68 ms。改善幅度受 T4-A 卡顿影响很大，其他会话仍有改善迹象。全部区间跨零，未达到稳定复现判据。

相对全程 SALAD，预取的排队差为 −39.66 [−112.31, 32.98] ms，端到端差为 −39.08 [−111.71, 33.56] ms。T4-D 第一轮 SALAD 端到端 P95 达 1,063.37 ms，也完整保留。两个 DINOv2 策略 Recall@1 均为 61.50%，调用率均为 8%，全程 SALAD 分别为 86% 和 100%。

复现时分别在独立 T4 运行前节命令，将会话标签依次换成 T4-D、T4-E、T4-F。收齐 A 至 F 的原始目录后运行 `python -m trustvpr.gp3_22ms_sensitivity`。会话汇总表按会话合并请求计算 P95，与逐轮配对差的均值口径不同。

[会话汇总](results/gp3_22ms_sensitivity/session_summary.csv) · [流顺序与卡顿](results/gp3_22ms_sensitivity/streams.csv) · [逐轮配对](results/gp3_22ms_sensitivity/paired_rounds.csv) · [各会话效应](results/gp3_22ms_sensitivity/session_effects.csv) · [主分析与逐一留出](results/gp3_22ms_sensitivity/leave_one_out.csv) · [区间图](results/gp3_22ms_sensitivity/sensitivity.png)

### 第三周 · 固定调用预算与 Pareto 前沿

在项目根目录运行 `.venv\Scripts\python.exe -m trustvpr.budget_pareto`。复用 cascade_compare 的同一轮 T4 扫档，无新增 GPU 计时。Nordland 验证段没有逐路径延迟，选档成本采用 SALAD 调用比例，不设置毫秒预算。夏冬 SALAD 缓存按 616–955 帧截取后双向检索，第一阶段用已有在线验证分数，±2 帧算命中。每个编码器从三种门控 × 九档阈值中，选实际验证调用率不超过预算且合并 680 条查询 Recall@1 最高的配置。平分优先调用少者，再按固定模型和门控顺序。分数严格低于阈值时回退。先写入固定配置，再读取独立测试和外测结果。

九个预算下验证最优均为 DINOv2。40% 用逻辑回归，其余用分差。ResNet18 的 10% 和 20% 用最大相似度，30%–90% 用逻辑回归。以下两列依次为 Recall@1（%）、实际调用率（%）、平均延迟（ms/查询）。测试按 NL1、NL2 共 680 条合并，外测按 GP1–GP3 共 600 条合并。

| 验证预算与配置 | Nordland 测试 | Gardens Point 外测 |
|---|---:|---:|
| ResNet18 最大相似度 10% | 35.44 / 20.59 / 18.79 | 83.33 / 52.50 / 21.26 |
| DINOv2 分差 10% | 43.68 / 6.62 / 23.62 | 71.33 / 3.00 / 20.45 |
| DINOv2 逻辑回归 40% | 76.62 / 49.71 / 31.69 | 83.67 / 61.17 / 31.41 |
| DINOv2 分差 50% | 64.56 / 38.38 / 29.47 | 77.83 / 25.33 / 24.57 |
| DINOv2 分差 80% | 84.41 / 69.12 / 35.08 | 84.17 / 49.33 / 28.71 |
| 全程 SALAD | 99.26 / 100 / 24.69 | 92.83 / 100 / 21.39 |

建议对调用配额紧张、配额中等、验证 Recall@1 至少 90% 三种需求分别采用 DINOv2 分差 10%、50%、80%。80% 是验证达标的最小档，外测和独立测试均未达到 90%。验证预算无法保证迁移后的调用率，尤其需要注意 40% 档切换门控带来的超支。若关注准确率和运行时间且没有调用上限，优先全程 SALAD。ResNet18 的 10% 档可作为低延迟对照，外测仅快 0.12 ms，不宜据此声称稳定加速。

每个场景比较 18 个固定级联配置与 3 个单模型。以最大 Recall@1 和最小成本为目标，至少一项严格更优且其他项不差才构成支配。两条前沿独立计算，evaluation.csv 另标出三目标联合前沿。前沿用于描述迁移后的表现，未用测试数据调整阈值。图中标注为验证预算，横轴为实际成本。延迟来自原始单请求匹配分支的实测，含解码、预处理、传输、推理、检索和同步，不含固定到达排队，不同阈值可能复用同一条计时。全部 147 行均用 path_samples.csv 核对。

[验证候选](results/budget_pareto/validation_candidates.csv) · [固定门控与阈值](results/budget_pareto/frozen_selection.csv) · [完整结果](results/budget_pareto/evaluation.csv) · [两类前沿点](results/budget_pareto/pareto_fronts.csv) · [Pareto 图](results/budget_pareto/pareto.png)

### 第三周 · DINOv2 分差门控的在线预算控制

每条已知长度 N 的序列单独分配 floor(N × 目标比例) 次 SALAD 调用。按帧号升序处理，固定策略沿用 Nordland 验证段分差阈值，含 40% 档。在线策略以验证集的九个分差阈值初始化长度为 64 的历史窗口。当前阈值取历史分差的线性插值分位数，分位水平为剩余配额除以含当前帧的剩余帧数。分差严格小于阈值才回退，做完决定再写入当前分差。配额耗尽时禁止回退，配额等于剩余帧数时强制回退。决策不读取未来分差或标签。此方法保证整段用足配额，不能保证每个前缀或任意滑窗的调用率。

同一台 Tesla T4 上，每帧随机打乱九档固定策略、九档在线策略和两个单模型的执行顺序。独立测试每方向 340 帧，外测每场景 200 帧，±2 帧判定。共 25,600 次实测，包含解码、预处理、检索、控制器、按需回退及同步，排除 ZIP 读取、离线建库、模型加载和预热。无预取或排队。单轮延迟只用于本次对照。固定策略各档命中和调用数与原始扫档一致。

| 数据集与配额 | 固定 → 在线 Recall@1 | 固定 → 在线调用率 | 固定 → 在线平均延迟 ms |
|---|---|---|---|
| Nordland 10% | 43.68 → 45.74% | 6.62 → 10% | 21.81 → 22.43 |
| Nordland 50% | 64.56 → 70.74% | 38.38 → 50% | 26.90 → 29.95 |
| Nordland 80% | 84.41 → 89.12% | 69.12 → 80% | 33.73 → 35.45 |
| Gardens Point 10% | 71.33 → 73.67% | 3.00 → 10% | 19.24 → 20.49 |
| Gardens Point 50% | 77.83 → 82.67% | 25.33 → 50% | 23.50 → 27.49 |
| Gardens Point 80% | 84.17 → 90.50% | 49.33 → 80% | 27.66 → 32.67 |

全部 45 个场景与预算组合的在线偏差为零。九档等权平均，固定策略实际调用率减目标值分别为 −8.64、−22.17 个百分点。在线 Recall@1 提升 4.66、4.78 个百分点，平均多用 1.75、4.00 ms。按同配额随机补足固定策略作对照，在线优势分别为 −0.06、+0.59 个百分点。主要改善来自使用剩余配额。随机对照由两种单模型逐帧命中解析求期望，无额外计时。comparison.csv 中 boundary_changes 统计触发配额边界且与固定路由不同的帧数。50% 档两个数据集分别有 9、4 帧。

以减少 SALAD 调用为目标时，80% 在线档在两组调用率前沿上，较全程 SALAD 分别少 10.15、2.33 个百分点。以延迟为目标时，仅 10% 在线档进入两组延迟前沿。全程 SALAD 平均 23.88、20.58 ms，Recall@1 为 99.26%、92.83%。调用配额和延迟上限需要分别评估。

复现时在 T4 环境运行 `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XFORMERS_DISABLED=1 python -m trustvpr.online_budget`，在项目根目录执行 `python -m trustvpr.online_budget_report` 校验原始数据并生成图表。单元测试使用 `python -m unittest discover -s tests`。

[逐查询](results/online_budget/per_query.csv) · [分场景汇总](results/online_budget/summary.csv) · [配对对照](results/online_budget/comparison.csv) · [前沿点](results/online_budget/pareto_fronts.csv) · [Pareto 图](results/online_budget/pareto.png) · [预算偏差与精度图](results/online_budget/budget_drift.png) · [计时协议](results/online_budget/protocol.json)

### 第三周 · 在相同 SALAD 配额下优先处理可纠正的查询

实验比较四种分配方法。在线分差门控沿用上节逐帧路由。错误概率模型用二分类逻辑回归预测 DINOv2 出错概率。净收益模型用多分类逻辑回归预测纠正、命中状态不变、改错三种结果，优先级为 P(纠正) − P(改错)。随机对照按每条序列等额均匀抽样的数学期望计算。两个学习模型只输入 DINOv2 相似度和 Top-10 分布的七个特征，SALAD 输出与真值只用于监督及评估。

训练使用 Nordland 981–2000，验证使用 616–955，双向独立建库。2,040 条训练样本中纠正 543 条，改错 14 条，余下 1,483 条命中状态不变。验证段没有改错样本。每个模型按 10%–90% 九档验证 Recall@1 等权平均选 C，平手取较小 C。错误概率取 0.01，净收益取 100。验证段平均 Recall@1 分别为 71.36% 和 69.30%。两种方案作为预设对照均保留，外测表现不参与参数选择。

模型冻结后在测试及外测按帧号递增回放。沿用 64 帧历史和每序列独立配额，将优先级取负后按验证段十分位数初始化。阈值只依赖过去分数、剩余帧数及剩余配额。每种策略逐帧决定是否回退，禁止事后按整段排序。回放使用 results/confidence/dinov2 的缓存特征及 results/online_budget 中同帧两种单模型的实测预测。已核对全部 1,280 帧的 DINOv2 首选帧、11,520 个分差决策以及所有序列配额。以下为 Recall@1（%）。

| 数据集与配额 | 随机期望 | 在线分差 | 错误概率 | 预期净收益 |
|---|---:|---:|---:|---:|
| Nordland 20% | 50.56 | 52.35 | 53.82 | 53.24 |
| Nordland 50% | 68.82 | 70.74 | 74.71 | 74.71 |
| Nordland 80% | 87.09 | 89.12 | 90.88 | 92.79 |
| Gardens Point 20% | 75.23 | 75.17 | 73.83 | 79.17 |
| Gardens Point 50% | 81.83 | 82.67 | 80.33 | 85.67 |
| Gardens Point 80% | 88.43 | 90.50 | 88.83 | 92.50 |

九档等权平均，净收益策略较分差在 Nordland 提高 2.55 个百分点，Gardens Point 提高 2.48 个百分点。50% 档在 Nordland 多命中 27 帧，在 Gardens Point 多命中 18 帧，后者由多纠正 16 帧和少改错 2 帧组成。NL1 的 10% 和 90% 分别下降 0.29 和 0.59 个百分点。错误概率在 Nordland 低预算 10%–40% 下更好。外测中净收益模型相对错误概率模型平均高 4.35 个百分点。

采用配对分块 bootstrap，对相同位置的多场景、各预算、各策略共同抽取不重叠连续帧块，10,000 次重采样，种子 42。20 帧块下九档平均增益相对分差的 95% 百分位区间分别为 [−0.13, 5.52] 和 [0.11, 5.02] 个百分点。改用 10 帧块后区间分别为 [−0.41, 5.75] 和 [约 0, 5.41]，后者下界略低于零。区间基于已完成路由的命中差，未重训练或重跑路由，无法代表新路线或新机器的变异。新模型未测端到端耗时。

运行 `python -m trustvpr.gain_routing` 重建模型、CSV 和图。在线接入时为每个序列构造一次 `PriorityBudget(models["gain"], length, 50)`，其中 models 为 models.json 的解析结果。将该对象传给 DINOv2 引擎的 `infer(payload, banks, "learned_priority", controller=controller)`。单元测试采用 `python -m unittest discover -s tests`。

[逐查询决策](results/gain_routing/per_query.csv) · [各预算结果](results/gain_routing/comparison.csv) · [配对区间](results/gain_routing/paired_intervals.csv) · [验证选参](results/gain_routing/validation.csv) · [模型参数](results/gain_routing/models.json) · [训练和评估标签](results/gain_routing/outcomes.csv) · [分配策略图](results/gain_routing/priority.png)

### 核心方法的部署评估 · 单台 Tesla T4 同机对照

使用冻结的净收益模型和原分差控制器。按每个场景的自然帧序处理，每帧随机排列 9 档净收益、9 档分差、1 次全程 SALAD。1,280 帧合计 24,320 次完整推理，batch size 为 1，计入解码、预处理、模型前向、检索、门控、回退和 CUDA 同步。排除 ZIP 读取、加载、建库及每策略每场景 8 帧预热。无排队和预取。全部 23,040 个级联决策及命中状态与此前回放一致，45 个场景与预算组合下两种策略的配额偏差均为零。

另在 50% 档用相同的已同步 GPU 相似度向量单测门控。每帧交替顺序配对 6 次，共 7,680 对。包含候选提取、必要的结果回传、打分及配额更新，排除图像编码与 SALAD 推理。该耗时已包含在完整请求内。单位为 ms。

| 数据集 | 分差均值 | 净收益均值 | 平均增量与配对 95% 区间 | 分差 P95 | 净收益 P95 |
|---|---:|---:|---:|---:|---:|
| Nordland 测试 | 0.222 | 0.534 | +0.312 [0.289, 0.340] | 0.286 | 0.728 |
| Gardens Point 外测 | 0.220 | 0.509 | +0.289 [0.261, 0.325] | 0.283 | 0.699 |

下表为单请求端到端实测，同一行各列依次是 Recall@1（%）、平均延迟和 P95（ms）。

| 数据集 | 50% 分差 | 50% 净收益 | 80% 净收益 | 全程 SALAD |
|---|---:|---:|---:|---:|
| Nordland 测试 | 70.74 / 36.62 / 68.82 | 74.71 / 37.89 / 77.91 | 92.79 / 44.02 / 100.24 | 99.26 / 28.22 / 67.55 |
| Gardens Point 外测 | 82.67 / 34.84 / 72.34 | 85.67 / 35.19 / 67.33 | 92.50 / 42.29 / 101.50 | 92.83 / 24.84 / 52.85 |

相同调用配额下，九档等权平均的净收益策略在 Nordland 和 Gardens Point 分别多命中 2.55 和 2.48 个百分点，平均耗时分别增加 1.46 和 0.84 ms。两种方法将回退分配给不同帧，观测到的完整延迟差还包含图像与执行波动。50% 档端到端平均差的配对 95% 区间分别为 [−0.94, 3.58] 和 [−1.85, 2.71] ms。采用 20 帧非重叠分块，按同位置联合重采样各方向或场景 10,000 次，门控重复先在帧内平均。区间仅描述本会话内变化，未做跨会话复测。

当 SALAD 调用有独立配额且能接受实测时延时，优先用净收益控制器。Gardens Point 80% 档少调 120 次 SALAD，较全程少命中 2 帧，但平均多用 17.44 ms，P95 高 48.65 ms。若本机延迟和精度优先，建议直接使用 SALAD。两个数据集均无净收益档进入平均延迟与精度的 Pareto 前沿。最低 10% 档相对全程 SALAD 的平均差为 +0.35 和 +1.54 ms，两者区间均跨零。当前实验无法证明加速，也未测能耗或并发吞吐。

复现时在 T4 环境运行 `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XFORMERS_DISABLED=1 python -m trustvpr.gain_t4`。取回结果后执行 `python -m trustvpr.gain_t4_report` 核对模型、配额、逐帧路由与计时并绘图。

[配对比较](results/gain_t4/comparison.csv) · [门控汇总（微秒）](results/gain_t4/gate_summary.csv) · [门控计时样本](results/gain_t4/gate_samples.csv) · [端到端汇总及前沿标记](results/gain_t4/summary.csv) · [逐查询与分阶段耗时](results/gain_t4/per_query.csv) · [回放核对](results/gain_t4/audit.csv) · [协议](results/gain_t4/protocol.json) · [部署图](results/gain_t4/deployment.png)

### 共享骨干实验 · 先检索全局特征，按需聚合局部特征

使用原 SALAD v1.0.0 权重。每张查询只解码一次并运行一次 ViT-B/14，取 CLS token 经 SALAD 自带的投影头获得 256 维归一化向量。参考库直接取 8,448 维完整描述子的前 256 维并重新归一化。基于全局检索分数提取七个置信度特征，在线预测完整聚合的纠错净收益。选择回退时复用同一批 patch token 和已投影的全局向量，执行局部聚类、Sinkhorn 分配、归一化和完整检索。跳过时不构造局部描述子。单独部署共享路径只需 SALAD 模型。

以原 Nordland 划分在训练段用全局和完整检索结果构建纠错标签，验证段按九档平均 Recall@1 选择逻辑回归 C，0.01 和 0.1 并列，取 0.01。在线控制只访问当前及历史全局检索结果，初始分位数来自验证段，沿用长度 64 的历史窗口和已知长度的整段配额。每场景重置。预算为完整描述子聚合比例。原双骨干每帧都跑 ViT-S，在回退时加跑 ViT-B。共享版每帧都跑 ViT-B，节省的是第二次骨干前向及未回退样本的局部聚合。相同聚合比例并不代表相同 FLOPs。

同一 T4 会话逐帧随机交错 20 项配置，包含两种结构各九档、纯全局和完整 SALAD。每项各 1,280 条查询，batch 1。计入解码到同步输出，排除读 ZIP、参考库构建、模型加载、预热，无排队。40 帧预热样本的完整向量最大绝对误差为 0，5,760 次共享回退结果全部与全程 SALAD 一致。原双骨干 11,520 条路由与命中状态均复现。单会话每配置每帧测量一次。

各列为 Recall@1（%）、平均延迟和 P95（ms）。

| 策略 | Nordland 独立测试 | Gardens Point 外测 |
|---|---:|---:|
| 纯全局 | 81.03 / 20.88 / 42.13 | 68.33 / 18.40 / 41.26 |
| 双骨干 50% | 74.71 / 30.01 / 59.71 | 85.67 / 27.62 / 54.29 |
| 共享 50% | 94.26 / 22.79 / 47.92 | 84.67 / 19.72 / 37.28 |
| 双骨干 80% | 92.79 / 36.24 / 73.69 | 92.50 / 34.35 / 69.76 |
| 共享 80% | 98.82 / 23.29 / 45.32 | 90.83 / 20.73 / 45.41 |
| 全程 SALAD | 99.26 / 23.73 / 51.65 | 92.83 / 21.00 / 51.36 |

50% 档下按回退帧统计，Nordland 的回退阶段从 17.50 降至 2.64 ms，Gardens Point 从 18.31 降至 2.57 ms。九档等权平均，相比双骨干，平均延迟分别减少 7.40 和 8.01 ms，Recall@1 分别变化 +20.16 和 −1.56 个百分点。两种结构的首阶段特征和门控都发生了变化，精度差不能单独归因于复用计算。

按连续 20 帧分块、同位置对齐方向或场景、配对重采样 10,000 次。共享减全程 SALAD 的 50% 档平均延迟差分别为 −0.94 ms [−1.45, −0.31] 和 −1.28 ms [−1.85, −0.72]，对应精度损失为 5.00 和 8.17 个百分点。80% 档损失缩至 0.44 和 2.00 个百分点，但平均延迟差区间分别为 [−0.95, +0.01] 和 [−0.92, +0.36] ms。区间为逐档 95% 百分位区间，仅描述本会话的帧间差异。重视精度并且不限制完整聚合时应保留全程 SALAD。若外测目标是达到原双骨干 50% 档的水平，可考虑共享 60% 档，实测 87.33% 和 20.35 ms，代价是完整聚合比例再增加 10 个百分点。这是基于所测数据的部署观察，未作为验证选参依据。

复现实验依次执行下列命令。第一步使用现有 SALAD 特征缓存，第二步在 T4 运行，需两套冻结门控和相应模型、数据。第三步使用取回的结果和原双骨干回放记录。

```bash
python -m trustvpr.shared_backbone
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XFORMERS_DISABLED=1 python -m trustvpr.shared_t4
python -m trustvpr.shared_report
python -m unittest discover -s tests
```

[验证选参](results/shared_backbone/validation.csv) · [共享门控](results/shared_backbone/models.json) · [逐查询](results/shared_t4/per_query.csv) · [全档汇总](results/shared_t4/summary.csv) · [配对差及区间](results/shared_t4/comparison.csv) · [一致性核对](results/shared_t4/audit.csv) · [计时协议](results/shared_t4/protocol.json) · [对比图](results/shared_t4/shared.png)

### 第三周 · 三因素消融实验

[完整消融报告](results/ablation/report.md)覆盖两种骨干架构、净收益与分差门控、在线配额与固定阈值的八种组合，并加入保持预测不变的 ViT-B 重算对照。20%、50%、80% 三档在同一台 T4 实测，另六档仅回放精度与调用率。50% 档下复用特征在两组数据都节省约 5.01 ms。共享骨干上，净收益门控相比在线分差的九档平均精度收益为 Nordland +0.20、Gardens Point +1.35 个百分点。在线控制消除了整段预算偏差。

[消融图](results/ablation/ablation.png) · [完整汇总](results/ablation/summary.csv) · [逐项比较](results/ablation/contrasts.csv) · [全因子效应](results/ablation/factorial.csv) · [T4 实现](trustvpr/ablation.py) · [分析代码](trustvpr/ablation_report.py)

## 第四周 · 失败案例与可解释性

[分析报告](results/week4/report.md) · 离线交互浏览器（本地生成） · 中文实验图集（本地生成） · [图表目录](results/week4/figures) · [错误清单](results/week4/tables/failures_50.csv)

共享骨干、净收益门控、50% 在线配额下的 131 次错误，包含 88 次漏纠正、29 次两条路径都错、14 次回退引入错误。用 `python -m trustvpr.week4_figures` 生成统计表和 10 张图，再用 `python -m trustvpr.week4_viewer` 构建独立 HTML。浏览器支持 20%、50%、80% 三档配额，查看 1,280 帧的在线决策、两条路径的图像对照与七项特征贡献。
