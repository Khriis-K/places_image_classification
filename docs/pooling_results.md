# Does top/bottom pooling improve Places365 recognition?

Adding top and bottom regional averages to ResNet-50’s global average improved single-crop validation top-1 at all three training seeds. The mean paired gain was **0.09 percentage points**, with individual gains from 0.02 to 0.13 points.

| Seed | Global top-1 | Global + 2×1 top-1 | Difference (pp) | Global top-5 | Global + 2×1 top-5 | Global images/s | Global + 2×1 images/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 56.70% | 56.83% | +0.13 | 86.67% | 86.65% | 1,097 | 1,091 |
| 1 | 56.73% | 56.75% | +0.02 | 86.69% | 86.67% | 1,102 | 1,094 |
| 2 | 56.65% | 56.78% | +0.13 | 86.64% | 86.74% | 1,109 | 1,094 |

**Tradeoff.** The direction of the top-1 gain repeated, though seed 1 was nearly tied. Top-5 fell by 0.02 points at seeds 0 and 1 and rose by 0.10 at seed 2. Training throughput fell at every seed, averaging about 10 fewer images/s (0.9%). Three seeds on one fixed validation split give limited evidence about the size of the gain. The wider classifier also adds parameters, so this comparison alone cannot attribute the gain to spatial layout.

**Protocol and source.** Both heads used the original pretrained ResNet-50 recipe, one V100, batch 256, peak LR 0.04, and ten epochs. Only the training seed varied across pairs. All six runs reached their best validation top-1 at epoch 10. Top-5 is from that epoch, and throughput covers all ten training epochs. Values come from the supplied CARC comparison output for `pooling-j2lEpFjU` and `pooling-repeat-yDapPuVq` (repeat jobs 15081747–15081750). [Repeat protocol](pooling_repeats.md)
