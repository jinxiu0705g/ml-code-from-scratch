# Attention & RL from scratch

一套给自己练习 PyTorch 手写题的代码。先选一道题生成留空版本，再用数值、梯度和边界条件检查答案。只需要 CPU，不下载模型。

**[Attention 实现](attention.py) · [RL 与偏好优化](alignment.py) · [Attention 测试](test_attention.py) · [RL 测试](test_alignment.py)**

## 先练一道 KV Cache

在 Python 3.11 虚拟环境里，从仓库根目录运行以下命令。

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v
python practice.py cache
cd drills/cache
python -m unittest -v
```

根目录完整实现应通过 22 个测试。进入练习目录后，`MultiHeadAttention.decode` 的函数体被挖空，对应测试会先失败。补全后重跑，要求按 3、1、3 个 token 分块解码与整段前向一致。重复生成同名练习会保留原文件并退出。运行 `python practice.py -h` 查看全部 16 道题。

## Attention 路线

| 练习名 | 动手写 | 面试时讲清楚 |
| --- | --- | --- |
| `sdpa` | 缩放点积、掩码和 Softmax | True 代表可见。整行遮住时如何避免 NaN？ |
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

## 参考资料

[Transformer](https://arxiv.org/abs/1706.03762) · [GQA](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [PPO](https://arxiv.org/abs/1707.06347) · [DPO](https://arxiv.org/abs/2305.18290) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071)

Copyright 2026 Gao Jinxiu · [Apache-2.0](LICENSE)
