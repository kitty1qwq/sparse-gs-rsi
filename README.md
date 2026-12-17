# 稀疏视角 3DGS 伪影检测器的自主决策与自训练

本仓库对应课程技术报告的最小有界 RSI 实验，提供训练代码、处理后特征、20 次正式运行的检查点与逐轮轨迹，以及复现与机制核验脚本。

## 任务与闭环

优化对象为基于 Transformer 的图块级高光度误差检测器。模型读取局部统计特征；256 个启动代理标签分为 192 个训练锚点与 64 个保护样本。后续主要使用 EMA 教师软伪标签，REINFORCE 控制器在三个预设动作中选择置信度阈值、扰动强度和学习率。候选模型通过无标签一致性、预测分布偏移和启动标签保护门反馈，决定提交或回滚，接受后更新教师。

![系统框架](figures/framework.png)

这属于预设动作空间内的自主优化，不是模型重写源代码；保护门仍依赖启动标签，不能称为完全无监督。代理目标也不是人工语义伪影真值。

## 数据来源与复现范围

原始照片来自 [NeRF On-the-go](https://github.com/cvg/nerf-on-the-go) 的 Fountain 场景。检测输入来自实验室归档的 [FSGS](https://github.com/VITA-Group/FSGS) 重建渲染：clean/clutter 与 3、6、12 视角组合，共 96 个渲染—参考图像对。每幅图缩放到 256×256，划分 64 个图块，共 6144 个样本；按相机分为训练/验证/测试，避免同一相机跨集合泄漏。

`data/patches.npz` 包含本实验的处理后统计特征与光度代理标签，足以复现检测器闭环。`manifest.json` 保留生成条件、阈值与源文件哈希；`metadata.json` 为相对来源路径，不代表原始图片已附带。本仓库不包含完整原始照片或 FSGS 重建训练，不能独立复现从照片开始的全部流程。原始数据的使用遵循原项目条款。

## 环境与运行

原实验：Linux、Python 3.12.16、PyTorch 2.7.1+cu128、NumPy 2.5.5。建议在有 NVIDIA GPU 的 Linux 服务器运行。不同 CUDA、驱动和软件版本可能造成数值与接纳分支差异；逐哈希一致仅针对相同环境。

```bash
git clone https://github.com/kitty1qwq/sparse-gs-rsi.git
cd sparse-gs-rsi
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# 根据 nvidia-smi 选择空闲 GPU；脚本不绑定实验室的卡号
CUDA_VISIBLE_DEVICES=0 bash launch.sh results
python replay.py aligned results
python -m unittest -v test_boundary.py
```

安装 PyTorch 时可根据服务器 CUDA 环境使用 PyTorch 官方提供的对应安装源。仅快速运行一个种子：

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --method rl --seeds 11 --out quick_rl
```

快速运行不等于完成 20 次全量复现，也不能直接交给要求全量目录的 `audit.py`。输出根目录内创建 `STOP` 文件将在下一轮前停止；检查点没有完整优化器和随机状态，暂不支持断点续训。

## 实际结果

四组各 5 个随机种子，每次 18 轮、每轮 40 步，另有 80 步预热。下表为五种子的平均测试 AP：

| 方法 | AP |
|---|---:|
| REINFORCE 自主决策 | 0.4730 |
| 固定动作 | 0.4667 |
| 冻结随机策略 | 0.4751 |
| 仅启动标签 | 0.4722 |

RL 的 90 轮候选中接受 7 轮。启动后新增参考标签查询为 0；后续批次伪标签样本曝光占 75%，计入预热后占全部曝光的 67.5%。结果证明闭环路径实际执行，尚不能证明 RL 稳定优于简单基线。不同组的样本曝光和 FLOP 并未严格匹配，不能据此主张计算效率优势。场景曾参与协议开发，不能称为完全未见外部测试。

## 如何验证自主决策和真实迭代

```bash
# 重新计算所有 360 轮奖励、保护门和参数谱系；读取已有日志不等于重新训练
python audit.py aligned
# 在 GPU 上逐轮重构 seed11 控制器梯度，核对哈希并移除奖励项作敏感性检验
CUDA_VISIBLE_DEVICES=0 python verify_mechanism_claims.py
# 实际训练两条隐藏标签投毒路径，比较结果
python -m unittest -v test_boundary.py
```

`trace.json` 含动作概率、奖励、候选/提交哈希、教师与策略哈希、伪标签 ID。拒绝轮保留父模型，接受轮提交候选。`replay.py` 比较独立重跑的结果和逐轮轨迹；`mechanism-audit-20261216/` 保存此前额外的新鲜重训与奖励敏感性证据。移除奖励项仅检验已观察状态上的策略参数敏感性，不是反事实在线性能实验。

## 文件导航

| 路径 | 用途 |
|---|---|
| run.py / model_base.py | 自训练、控制器、反馈门及 Transformer |
| prepare.py | 从外部原始渲染构建特征，需要自行准备源图像 |
| data/ | 冻结处理后输入与来源清单 |
| aligned/ | 20 次正式运行、360 轮轨迹和最终检查点 |
| reproduction/ | 原环境重放与边界测试记录 |
| mechanism-audit-20261216/ | 后续机制核验记录 |
| report/ | 含仓库链接的 Word 技术报告 |

AI 工具参与代码和文档辅助整理。报告结论以归档轨迹为准；实验者应能独立解释奖励、接纳条件、失败轮次与局限性。
