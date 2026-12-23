# ML Code From Scratch · PyTorch 手写题

[![Tests](https://github.com/jinxiu0705g/ml-code-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/jinxiu0705g/ml-code-from-scratch/actions/workflows/tests.yml) · [English](README.md) · [逐题论文与追问索引](README.md#exercise-index)

29 道手写题，49 个测试。先生成留空版本，再用数值、梯度和边界条件检查答案。只需要 CPU，不下载模型。

| 路线 | 参考实现 | 对照测试 |
| --- | --- | --- |
| 概率、损失和归一化 · 8 题 | [basics.py](basics.py) | [数值与梯度](test_basics.py) |
| Top-k 和生成采样 · 4 题 | [decoding.py](decoding.py) | [排序、阈值与采样](test_decoding.py) |
| Attention · 9 题 | [attention.py](attention.py) | [掩码与缓存](test_attention.py) |
| 强化学习与偏好优化 · 8 题 | [alignment.py](alignment.py) | [目标函数](test_alignment.py) |

## 先练一道 Softmax

在 Python 3.11 虚拟环境里，从仓库根目录运行以下命令。

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v
python practice.py softmax
cd drills/softmax
python -m unittest -v
```

进入练习目录后，打开 `basics.py`，找到 `raise NotImplementedError("Your turn")`，补全函数体再重跑测试。先试着只用基础算子，不调用同名库函数。测试里可以看到 PyTorch 对照结果。

回到仓库根目录，运行 `python practice.py -h` 查看全部题名。重复生成同名练习会保留原文件并退出。想练分块解码就运行 `python practice.py cache`，目标是按 3、1、3 个 token 解码与整段前向一致。

## 概率、损失和归一化

| 练习名 | 动手写 | 面试追问 |
| --- | --- | --- |
| `softmax` | 沿任意维归一化，处理大数与部分掩码 | 每行减去同一个数，为什么概率不变？ |
| `softmax_backward` | 已知输出和上游梯度，计算输入梯度 | 怎样避免构造 N × N 的雅可比矩阵？ |
| `log_softmax` | 用平移后的 logits 计算对数概率 | 输入 [0, −1000]，先做 Softmax 再取对数会怎样？ |
| `cross_entropy` | 提取目标类别的对数概率，忽略填充标签 | 平均损失的分母该用哪些位置？ |
| `kl` | 给定两个概率分布，沿最后一维计算 KL(P ∥ Q) | P 为零和 Q 为零分别如何处理？ |
| `kl_logits` | 从两组有限 logits 计算 KL，并验证两边的梯度 | 为什么可以直接用 log Q，不必先求 Q？ |
| `layer_norm` | 逐样本对最后一维标准化并做仿射变换 | 为什么这里用总体方差？ |
| `rms_norm` | 均方根归一化与逐特征缩放 | 常数向量通过这两种归一化后有什么差异？ |

**两道口算自测**

- 若 y = softmax(x)，上游梯度为 g，则输入梯度为 `y * (g - sum(g * y))`，求和沿归一化维并保留维度。该维的输入梯度之和应接近零。
- P = [1, 0]，Q = [0.5, 0.5]。KL(P ∥ Q) = ln 2，KL(Q ∥ P) = +∞。给零概率强行加一个很小的常数会改变题意。

以上损失题约定输入形状为 [..., C]，类别在最后一维。`kl` 和 `kl_logits` 返回每行的值，使用自然对数。`cross_entropy` 返回有效标签上的均值。Softmax 遇到整行被屏蔽时显式报错，注意力题的约定则是该行输出零。

## Top-k 和生成采样

| 练习名 | 动手写 | 面试追问 |
| --- | --- | --- |
| `topk` | 不调用 sort、heapq 或 torch.topk，手写小根堆，从数据流里找最大 K 个数 | 为什么堆顶要放当前候选中最小的数？ |
| `top_k_filter` | 在词表轴保留 K 个位置，其他分数设为 −∞ | 第 K 名并列时，怎样保证只选 K 个位置？ |
| `top_p_filter` | 保留累计概率达到 p 的最短降序前缀，恢复原 token 顺序 | 跨过阈值的那个 token 要保留吗？ |
| `sample` | 依次应用温度、Top-k、Top-p，归一化后抽一个 token | 为什么先过滤再重新归一化会改变后续候选集？ |

**同一道 Top-k 的两种问法**

- `python practice.py topk` 练算法。输入 [3, 5, 5, 1]，K = 2，应返回 [5, 5]。对于 1 ≤ K ≤ N，时间 O(N log(K+1))，额外空间 O(K)。K = 0 时直接返回空列表。
- `python practice.py top_k_filter` 练解码。输入 logits [2, 5, 2, 2]，K = 2，结果是 [2, 5, −∞, −∞]。按分数降序稳定排序，同分时 token ID 小的优先。教学版为清晰起见使用全排序。

Top-p 示例：概率 [0.1, 0.6, 0.3]，p = 0.8，保留原下标 1 和 2。最高的 0.6 不够，加入 0.3 才达到阈值。采样题约定温度为零时贪心解码。

## Attention 路线

| 练习名 | 动手写 | 面试时讲清楚 |
| --- | --- | --- |
| `sdpa` | 缩放点积、掩码和 Softmax | True 代表可见。整行遮住时如何避免 NaN？ |
| `tiled` | 按块计算注意力，用运行最大值、归一化常数和加权和更新结果 | 新块的最大值变大，为什么旧的分子和分母都要缩放？ |
| `heads` | 拆头与合头 | [B,T,D] 如何变成 [B,H,T,d]？ |
| `cross` | 自注意力与交叉注意力的投影 | Q 来自当前序列，K/V 来自上下文，长度可不同 |
| `gqa` | MHA、MQA、GQA | 8 个 Q 头分别配 8、1、2 个 KV 头时，哪些参数和缓存发生变化？ |
| `cache` | 多 token 增量解码 | 已有 P 个 token，新片段中第 i 行可看到第 P+i 列 |
| `rope` | 成对旋转与位置偏移 | 解码时为什么要加入缓存长度？ |
| `mla` | 低秩 KV 与解耦 RoPE | 缓存包括压缩向量和独立的位置键 |
| `block` | Pre-Norm Transformer | 两个残差分支分别使用自己的 LayerNorm |

`MultiHeadAttention(64, 8, kv_heads=2)` 是 GQA。省略 `kv_heads` 为 MHA，设为 1 为 MQA。单头 self-attention 用 `MultiHeadAttention(64, 1)`。教学版按需复制 KV 头，缓存保留原头数。MLA 会重建历史 K/V，未实现矩阵吸收或融合内核。

## 强化学习与偏好优化路线

| 练习名 | 核心问题 |
| --- | --- |
| `dpo` | chosen 与 rejected 的序列对数概率分别减去参考策略，再取两者差。参考模型为什么不回传梯度？ |
| `gae` | 倒序递推。真正终止时截断，采样窗口结束时保留 bootstrap。 |
| `ppo` / `value_loss` | 分别实现裁剪策略损失和掩码价值回归。负优势触发哪侧裁剪？ |
| `group_advantage` | 每个 prompt 一组奖励，组内方差为零时如何处理？ |
| `grpo` | token 级概率比、参考策略 KL、逐回答平均 |
| `dapo` | 非对称裁剪与有效 token 总平均，未包含动态采样和超长奖励塑形 |
| `gspo` | 对有效 token 的 log ratio 求平均再取指数，逐序列裁剪 |

GAE 的值函数输入形状为 `[B,T+1]`。分组目标使用 `[B,G,T]` 对数概率、同形布尔掩码和 `[B,G]` 奖励，拒绝全空回答。这里单独练目标函数。想看一轮真实参数更新，可运行 [GRPO 微型训练实验](https://github.com/jinxiu0705g/grpo_reproduce)。

## 分块注意力

运行 `python practice.py tiled`。每个查询块维护行最大值、归一化分母和加权值之和。新块抬高最大值时，先将旧的分子与分母乘以同一缩放因子，再累加新块。全遮蔽行返回零。测试覆盖不等长序列、尾块、半精度和 Q/K/V 梯度。此实现用于理解 [在线归一化](https://arxiv.org/abs/1805.02867) 与 [FlashAttention](https://arxiv.org/abs/2205.14135) 的分块思路，反向传播仍依赖 PyTorch 自动求导，没有实现融合内核。

## 参考资料

[Transformer](https://arxiv.org/abs/1706.03762) · [GQA](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [PPO](https://arxiv.org/abs/1707.06347) · [DPO](https://arxiv.org/abs/2305.18290) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071)

Copyright 2026 Gao Jinxiu · [Apache-2.0](LICENSE)
