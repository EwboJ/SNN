# 走廊三分类实验运行说明

训练入口为 corridor_queue.py，统一推理入口为 corridor_infer.py。两者只涉及离线走廊分类，不会连接机器人。旧版 ablation.py 是 CIFAR 入口，与此队列无关。

## fsr 训练

在 SNNRet310 环境的 /home/fsr/Files/SNN-ablation 内运行。原数据集从相邻 SNN 目录读取。先前的 or、sum、xor_or 三个 seed42 结果应原样保留。请只启动一个队列，训练期间保持终端连接，不切换工作树。

~~~bash
cd /home/fsr/Files/SNN-ablation
python corridor_queue.py
python -u corridor_queue.py --run
~~~

如只想先跑两个组件，第二条 Python 命令加 --stage components。按以下先后顺序运行。

| stage | 训练任务 | 组数 |
| --- | --- | --- |
| components | 早期 APLIF，seed 42，none 和 inner_xor | 2 |
| residuals | 早期 APLIF，seed 43、44，各跑 or、xor_or、sum | 6 |
| neurons | seed 43、44，各跑 PLIF 和 LIF 的 xor_or | 4 |

参数沿用首批三组。训练 80 轮（脚本上界 81），训练批量 16，48×64，基础通道 32，三个阶段各 18 个 BasicBlock，T=4，按类别加权采样。各组按验证准确率保存最佳权重。结果路径为 checkpoints/corridor_ablation/seed*/corridor_task。控制台提示当前日志路径，另开终端用 tail -f 跟踪该文件。

同形块中 inner_xor 仅在第一层发放后与输入异或，第二层发放后直接返回。none 去掉两个融合位置。跨阶段投影不变。输出端的 xor 是另一项实验。

## 给导航实验让出 GPU

~~~bash
cd /home/fsr/Files/SNN-ablation
touch checkpoints/corridor_ablation/PAUSE
~~~

队列在当前组结束后停下。检查控制台确认已经退出。准备恢复时只移除上述标志，然后重新执行队列。

~~~bash
unlink checkpoints/corridor_ablation/PAUSE
python -u corridor_queue.py --run --resume
~~~

已完成组由最终指标和检查点识别。意外断开后 --resume 只对留有队列命令记录、配置一致的未完成组生效。按最近可用的完整轮次恢复网络、优化器、学习率和最佳分数。旧训练入口没有保存随机采样器状态，意外恢复不能保证与未中断训练逐位一致。若目录中没有可用检查点，保留原目录并改名至队列扫描范围外，再对该组重新开始。完整实验优先采用组间暂停。不要在同一个输出目录内混用其他数据和训练配置。

## 复评与汇总

将新增结果按 seed 保留原层级。推理只要求每个已完成模型的 best_model.ckpt 和 final_test_metrics.json，但建议另存完整日志和所有检查点。跨主机传送时使用 SHA-256 校验。不要带回服务器 worktree 的 .git 文件。推理和报表可在 Windows 主仓库内运行，以下第二个输入路径对应首次复制的目录。

~~~powershell
Set-Location F:\Learning\SNN\SNN
python -B corridor_infer.py ../SNN-ablation/SNN-ablation/checkpoints/corridor_ablation checkpoint/corridor_task/raw_data --out results/corridor_1c
python -B corridor_report.py results/corridor_1c
~~~

不要把正在训练的目录作为输入。后续将其余已完成模型作为额外位置参数传给推理程序，再汇总。使用同一输出目录可复用已有结果。校验权重、测试数据摘要和推理环境，变化时单独指定 --out。默认批量 64，原始 fsr 复核可另选 --batch 16 并使用单独目录。原始早期 APLIF 联合连接 seed 42 的批量 32 结果独立保留，不混入批量 16 的对照。原始 ADD 只在本任务的 BasicBlock 中映射为 xor_or，早期神经元依靠配置与权重键识别，严格加载。

index.html 支持离线筛选和模型切换。summary.csv 中 recorded 与 accuracy 分别为归档和复评准确率。delta_frames 是复评正确数减去原正确数，reproduced 仅检查总体准确率，不能表示逐帧预测完全一致。类别 0、1、2 为左、直、右。列为预测、行为真实。宏平均固定三类，分母为零计 0。逐轨迹、阶段按帧统计正确数及准确率。paired.csv 的 A 为早期 APLIF 联合结构。disagreements.csv 逐帧列出三种结构判断不一致的位置。components.csv 在同一 seed 四个组合齐全后生成，使用条件差和二阶差分。grouped.csv 按神经元、连接、T 和训练批量分组，标准差使用样本标准差。既有测试集不参与重新选模。

发放率分母为全部时间步、所有神经元层的元素数。layers.csv 里 spike 行统计神经元发放，merge 行只统计同形块输出大于 1 的元素。逻辑融合保持二值不意味着能耗更低。不同设备、批量和软件版本可能导致输出差异。计时只用于同一环境下参考，导航闭环仍需单独验证。
