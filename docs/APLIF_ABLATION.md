# APLIF 残差消融实验操作与论文方法草稿

本分支从 SNN 的 mode 提交 ea1421887af30a771a796e834f10b3f2163da274 分出。新增 CIFAR-10 实验只使用 ablation.py。旧 train.py 保留历史 CIFAR 流程和走廊训练。以下命令均在新工作目录的仓库根目录执行。

## 独立目录和环境

在已经登录的 Linux 训练机上运行。首次用 worktree 时，原仓库继续留在原分支。新目录必须尚不存在。数据留在原目录。不要清理旧训练目录。

~~~bash
cd /home/fsr/Files/SNN
git status -sb
git fetch origin codex/aplif-residual-ablation
git worktree add -b codex/aplif-residual-ablation ../SNN-ablation FETCH_HEAD
cd ../SNN-ablation
git rev-parse HEAD
nvidia-smi
python -c "import torch, torchvision, spikingjelly.clock_driven; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python -B test_ablation.py
~~~

后续更新仅在无运行中实验时进行。在新目录运行 git fetch origin codex/aplif-residual-ablation 和 git merge --ff-only FETCH_HEAD。核对提交，再开始新实验。使用原训练环境，需支持 spikingjelly.clock_driven、torch.load(weights_only=True) 和 torchvision。汇总绘图使用 Python 标准库。不要在同一输出根目录并行写入。

## 先短测，再决定训练批次

~~~bash
cd /home/fsr/Files/SNN-ablation
DATA=/home/fsr/Files/SNN/data/CIFAR-10
python ablation.py --plan
python ablation.py --smoke --data "$DATA" --workers 0 --batch 2 --resume
~~~

短测从原训练集的十个类别各取一张训练和一张验证图像，训练一轮，重新加载最佳权重，再用这十张验证图检查统计流程。检查 checkpoints/ablation/smoke/summary.csv 中八行的 split 均为 smoke_val。短测不产生论文性能证据。正式批量 16 是否适合服务器显存需另行核验，可先换用 --batch 16 --out checkpoints/check_memory 短测，但短测只有十张图，不能据此保证满批显存。

确认预算后再执行正式命令。以下先跑配对主对照，再补其余各组。每次重新登录都需重新设置 DATA。建议在 tmux 会话内按顺序运行，遇到报错先停止排查。

~~~bash
DATA=/home/fsr/Files/SNN/data/CIFAR-10
python -u ablation.py --formal --data "$DATA" --modes standard or --resume
python -u ablation.py --formal --data "$DATA" --modes xor xor_or none sum and iand --resume
python -u ablation.py --formal --data "$DATA" --neurons LIF PLIF APLIF --modes or --resume
python -u ablation.py --formal --data "$DATA" --depths 44 56 --modes standard or xor_or --resume
python -u ablation.py --formal --data "$DATA" --steps 4 8 --seeds 42 43 44 --modes standard or xor_or --resume
python report_ablation.py checkpoints/ablation/formal
~~~

所有多值参数取笛卡尔积。先把 --formal 换成 --plan 检查组合。默认 EARLY_APLIF、深度 110、T=8、种子 42。--resume 只对同配置、同源码摘要、同设备记录生效，跳过已有 metrics.json 的组，从 latest.pt 的下一轮恢复其余组。没有 latest.pt 的未完成组从头开始。更改批量或训练协议须用全新的 --out，并对全部比较组保持一致。不能把一组 best.pt 当作另一组的初始化。每个输出目录保留以下文件。

| 文件 | 用途 |
|---|---|
| config.json | 训练参数、源文件摘要、验证索引摘要、设备与版本 |
| best.pt | 验证准确率最高的首个轮次和权重 |
| latest.pt | 最近完整轮次、模型、优化器、调度器和历史 |
| history.json | 每轮训练和验证准确率及损失 |
| metrics.json | 最优模型的最终评估与分层统计 |

每组完成时更新 summary.csv。report_ablation.py 读取正式结果，输出 grouped.csv、curves.csv 和 accuracy.svg。均值和样本标准差基于实际完成的种子，单种子标准差留空。比较前检查分组中的种子是否一致。准确率字段为 0 至 1 比例，图中使用百分数。运行产物保留在忽略目录，跨主机复制后核对 SHA-256。

## 论文方法草稿

在输入衰减开启、复位电位为零的条件下，令 α = sigmoid(w)，其中 w 为可学习参数。早期 APLIF 的充电方程为

    H(t) = V(t−1) + α[X(t)−V(t−1)] − exp(V(t−1)−Vth)/(10α)

阈值固定为 1，初始时间常数为 2。附加项使用充电前的膜电位，其系数与可学习时间常数耦合。EARLY_APLIF 恢复自 51c2952 在上述条件下的实现。PLIF 与 EARLY_APLIF 的配对比较用于考察该附加项。当前 APLIF 单列为自适应阈值对照，β=1.2，关闭独立指数泄漏。历史 90.10% 来自不同实验协议，不作为本表中的配对结果。

以 A 表示块输入，Z 表示主分支最后一次发放前的归一化输出，B 表示该层发放的脉冲。各模式仅改变形状不变的块。所有组的投影块均先相加再发放，以保持跨阶段的维度转换一致。因此 none 表示移除同形块的跳连，网络仍有投影捷径。

| 模式 | 融合方式 |
|---|---|
| none | B |
| standard | 对 Z+A 发放脉冲 |
| sum | A+B，后续块输入可超过 1 |
| and | AB |
| iand | A(1−B) |
| or | A+B−AB |
| xor | A+B−2AB |
| xor_or | 内部 XOR 后在输出端使用 OR |

CIFAR 的 Bottleneck 中，外部输入通道数为内部宽度的四倍。新增 xor_or 将 sn1 和 sn2 的同宽输出异或后送入第三个卷积。走廊 BasicBlock 则将输入和 sn1 输出异或后送入第二个卷积。两者的 XOR 位置不同。旧 ADD 在前者对应 or，在后者对应 xor_or。只有对二值输入才能将上述多项式解释为真值运算。比较 standard 和 or 时，融合相对发放的位置也发生变化。隔离逻辑运算的影响时应比较发放后融合的组。

深度 44、56、110 分别使用 [3,8,3]、[3,12,3]、[19,14,3] 个瓶颈块，计入输入卷积和分类层，忽略投影卷积。使用种子 42 将 CIFAR-10 原训练集各类固定留出 500 张作验证，共 45000 张训练、5000 张验证。训练使用随机裁剪、水平翻转、色彩扰动及旋转，验证和测试仅做张量转换和归一化。每组独立初始化，默认交叉熵，Adam，学习率 0.002，每 40 轮乘 0.1，批量 16，训练 151 轮。每批结束重置脉冲状态。按验证集选轮次后在 10000 张测试图像上评估。预先确定比较组，避免根据测试结果筛选配置。

spike_rate 统计所有 BaseNode 在全部时间步的脉冲总数除以相应元素总数。nonbinary 统计同形块输出中取值不为 0 或 1 的元素占比。ms_per_image 为同一批次预热 3 次后重复 10 次前向与重置的同步平均每图耗时，排除数据加载和设备传输。该量受硬件和批量影响。脉冲计数不能直接换算为硬件功耗。

## 第二阶段走廊验证

确认 CIFAR 组别和走廊数据路径后，在同一新工作目录执行。先核验 train、val、test 下的 labels.csv 和图像链接。每个种子用独立父目录，旧脚本会从 -out_dir 的上一级写到 corridor_task。避免对已有结果重复执行。

~~~bash
ROOT=/home/fsr/Files/SNN/data/stage1/action3_balanced_v1
for mode in standard or xor_or; do
    python train.py --dataset corridor_task --task_root "$ROOT" \
      --task_name action3_balanced --task_num_classes 3 --encoding rate \
      --neuron_type EARLY_APLIF --residual_mode "$mode" --seed 42 -T 4 \
      --class_balance weighted_sampler -b 16 -epochs 80 --final_test \
      -out_dir ./checkpoints/corridor_seed42/base || break
done
~~~

此为第二阶段候选协议。走廊的历史监测逻辑与新 CIFAR 统计不同，不能跨脚本直接比较发放率。
