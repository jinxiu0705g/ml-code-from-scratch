# ML Code From Scratch

[![Tests](https://github.com/jinxiu0705g/ml-code-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/jinxiu0705g/ml-code-from-scratch/actions/workflows/tests.yml) · [简体中文](README.zh-CN.md) · [29 exercises](#exercise-index) · [Apache 2.0](LICENSE)

**Can you implement attention without materializing the entire score matrix?** Generate a starter file, implement the missing function, then check outputs, gradients and corner cases against PyTorch. The 49 tests run on CPU with no model downloads.

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -v
python practice.py tiled
```

Open `drills/tiled/attention.py`, replace `raise NotImplementedError("Your turn")` and run `python -m unittest -v` inside that folder. Use `python practice.py -h` at the repository root for the other exercises. Generating a drill preserves any existing work.

### Worked example · tiled attention

For each query tile, keep a running maximum **m**, denominator **l** and value numerator **z**. Each new key tile can increase the maximum to **m′**. Multiply **both** old accumulators by exp(m − m′) before adding the new contributions. Normalize only after the last key tile.

[Tests](test_attention.py) compare outputs and gradients for Q, K and V with unequal sequence lengths, a fully masked row, a masked prefix and tile sizes 1, 4 and 32. Another test covers half-precision inputs. This is a readable PyTorch forward pass. Autograd can retain intermediate blocks for backward. There is no fused kernel or claimed hardware speedup.


## Exercise index

The command names link to the reference implementations. Each row gives an interview question or a primary source. The labels are for practice, with no claim that a specific employer asked them.

| Exercise | What to explain | Reading or check |
| --- | --- | --- |
| [softmax](basics.py) | Subtract the row maximum before exponentiating. | Which translations leave the result unchanged? |
| [softmax_backward](basics.py) | Compute a vector-Jacobian product without a square matrix. | What is the sum of the input gradients? |
| [log_softmax](basics.py) | Use log-sum-exp. | Try logits [0, −1000]. |
| [cross_entropy](basics.py) | Select the correct log probabilities. | How does padding affect the denominator? |
| [kl](basics.py) | Identify support mismatches. | What happens at zero probability? |
| [kl_logits](basics.py) | Work in log probability space. | Check both gradients and direction. |
| [layer_norm](basics.py) | Normalize along feature axes. | [Layer normalization](https://arxiv.org/abs/1607.06450) |
| [rms_norm](basics.py) | Track the missing centering step. | [RMSNorm](https://arxiv.org/abs/1910.07467) |
| [topk](decoding.py) | Maintain the largest entries in a stream. | What is the time and memory bound? |
| [top_k_filter](decoding.py) | Mask a vocabulary by rank. | What do ties at the cutoff mean? |
| [top_p_filter](decoding.py) | Keep the first token crossing the cumulative threshold. | [Nucleus sampling](https://arxiv.org/abs/1904.09751) |
| [sample](decoding.py) | Apply temperature and sample. | Which tokens can be returned? |
| [sdpa](attention.py) | Handle fully hidden rows. | [Scaled dot-product attention](https://arxiv.org/abs/1706.03762) |
| [tiled](attention.py) | Merge maxima, sums and weighted values. | [Online softmax](https://arxiv.org/abs/1805.02867) · [FlashAttention](https://arxiv.org/abs/2205.14135) |
| [heads](attention.py) | Move the head axis into place. | Can splitting and merging recover the input? |
| [cross](attention.py) | Derive Q and KV from different sources. | May query and context lengths differ? |
| [gqa](attention.py) | Share KV heads across query groups. | [Grouped-query attention](https://arxiv.org/abs/2305.13245) |
| [cache](attention.py) | Offset a causal mask for chunked decoding. | Compare chunks 3, 1, 3 with one full pass. |
| [rope](attention.py) | Rotate feature pairs by position. | [RoFormer](https://arxiv.org/abs/2104.09864) |
| [mla](attention.py) | Cache a latent vector and positional key. | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) |
| [block](attention.py) | Compose pre-norm residual branches. | Where should each normalization go? |
| [dpo](alignment.py) | Separate chosen and rejected log ratios. | [DPO](https://arxiv.org/abs/2305.18290) |
| [gae](alignment.py) | Run the recurrence backward. | [GAE](https://arxiv.org/abs/1506.02438) |
| [ppo](alignment.py) | Reverse the clipping logic for negative advantage. | [PPO](https://arxiv.org/abs/1707.06347) |
| [value_loss](alignment.py) | Compare clipped and unclipped residuals. | Why take the larger loss? |
| [group_advantage](alignment.py) | Standardize within a prompt. | What happens when all rewards agree? |
| [grpo](alignment.py) | Mask padding and aggregate by completion. | [DeepSeekMath](https://arxiv.org/abs/2402.03300) |
| [dapo](alignment.py) | Separate the two clip widths and token weights. | [DAPO](https://arxiv.org/abs/2503.14476) |
| [gspo](alignment.py) | Derive a length-normalized sequence ratio. | [GSPO](https://arxiv.org/abs/2507.18071) |


### Scope

These exercises isolate numerical ideas from their training systems. For a controlled experiment on how clipping and aggregation interact, see [GRPO under a microscope](https://github.com/jinxiu0705g/grpo_reproduce).
