# 从检查数字到重新训练

在仓库根目录执行。可先运行第一步，后续各步相互独立。请保持归档文件原始换行，训练前会核对文件摘要。

## 1　离线核查结果

```bash
python -m pip install "numpy>=1.26,<3"
python report.py --check
python run.py verify
```

[run.py](../run.py) 先检查冻结清单中的代码、输入和 50 份权重，再读取 [results](../results) 中的三个 NumPy 压缩文件。每个文件的 `hit` 是「模型组 × 随机种子 × 条件 × 图片」布尔数组。其余字段 `groups, seeds, views, ids` 指明各轴的顺序。验证集取自末轮记录，历史与外部数据从冻结模型预测概率的最大值与真值比较得到。只保留前五个条件。

脚本核对所有组的均值、种子间样本标准差、各方向和各次得分，按原图编号做 10,000 次配对重抽样，复算 AB 与 T 的五条件和原图差值区间。它不加载模型。另一个入口 [report.py](../report.py) 按样本编号读取原图，从最外侧的像素判断平移时是否丢失笔画，再分别统计纠正与新增的错误。加上 `--check` 会核对已发布的[核算表](checks.md)。预期最后显示 `PASS`。

## 2　用归档模型重新预测

完整实验使用 Windows、Python 3.14.2、PyTorch 2.14.1+cu130 和 RTX 4060 Laptop。可按硬件安装适用的 [PyTorch](https://pytorch.org/get-started/locally/)，仅回放需要 NumPy 和 PyTorch。完整依赖版本记录在 [requirements.txt](../requirements.txt)。

```bash
python run.py replay
python run.py replay --device cuda --external
```

第一条在 CPU 上检验 UCI 验证集和历史测试集。第二条要求 CUDA，并在首次运行时下载 MNIST 官方测试文件，CPU 用户可去掉 `--device cuda`。默认不下载。每个 UCI 分区核对 191,250 个对错标记，MNIST 核对 2,500,000 个。浮点计算可能随硬件而变，若出现任何差异，脚本会报告数量并返回非零状态。这里对比的是分类是否正确，错误类别或概率仍可能有差异。

## 3　测试与重新训练

建议使用独立虚拟环境。先安装与设备匹配的 PyTorch，再运行以下命令。选择一条训练命令即可。

```bash
python -m pip install -r requirements.txt
python run.py test
python run.py train --device cuda --out runs/cuda01
python run.py train --device cpu --out runs/cpu01
```

- 测试会在 `runs/test` 中复制输入，运行两组单元测试及双精度梯度检查。无 CUDA 的机器会跳过部分测试。再次执行请用 `--out` 指定新目录。
- 训练按[完整流程](../experiment/05_完整工程源码/reproduce.py)依次进行 20 次预试、50 次正式训练、验证回放、冻结、计时、历史与外部评估。新目录里 06 保存模型，07 保存逐轮日志和预测，08 保存验证汇总，09 保存跨域结果。外部评估需要联网。完整训练耗时和数值随设备而变。
- `python case.py` 从权重重新生成入口案例，`python plot.py` 从逐图记录生成结果图。案例和训练可选参数 `--figures` 所需中文字体为微软雅黑、思源黑体、Noto Sans CJK SC 或黑体之一。该参数只用于 `run.py train`。
- [训练入口](../experiment/05_完整工程源码/train.py)的 `choose_lr` 决定共用学习率。[ablation.py](../experiment/05_完整工程源码/ablation.py) 的 `choose` 按原图门槛和综合得分挑选方案，`freeze` 锁定全部末轮模型。[metrics.py](../experiment/05_完整工程源码/metrics.py) 的 `paired` 对齐种子和样本，防止把同一张图的五个版本当成独立样本。
- 发布前已在归档模型上完成 CPU 同域回放、CUDA 三个分区回放和 42 项测试。原始训练按阶段执行，发布核验没有重复训练 70 次。GitHub Actions 执行结果核查、逐图表格核对和 CPU 测试，GPU 专项测试在无 CUDA 的环境中会跳过。
