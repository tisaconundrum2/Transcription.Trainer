# Training Ideas & Research Directions

## LR Schedule Improvements

### Cosine with Warm Restarts (SGDR)
**Paper**: [Loshchilov & Hutter 2016](https://arxiv.org/abs/1608.03983)

When the loss plateaus, instead of manually branching with a new LR, the schedule
automatically bumps the LR back up for a cycle, explores, then decays again. Each
restart lets the optimizer escape the current basin and find a better one.

**Implementation sketch**: Add `WarmRestartPeriod` and `WarmRestartMultiplier` to
`GrassmannConfig`. The period defines how many steps per cycle (e.g. 1 epoch worth),
and the multiplier lengthens successive cycles (e.g. 2× means first cycle is 1 epoch,
second is 2, third is 4). The LR formula becomes:

```
cycleProgress = stepWithinCycle / currentCycleLength
lr = baseLR × 0.5 × (1 + cos(π × cycleProgress))
```

At the end of each cycle, reset `stepWithinCycle = 0` and optionally grow the cycle
length. This is stateless — resume computes the current cycle from global step.

**Why it fits**: We've been manually doing warm restarts by branching from checkpoints
with a higher LR. This automates the pattern. Single-GPU friendly, no extra compute.

**Risk**: Restarting too aggressively can undo good progress. The first cycle length
and restart LR need to be tuned — start conservative (restart to 50% of base LR,
1-epoch cycles).

---

### Population-Based Training (PBT)
**Paper**: [Jaderberg et al. 2017](https://arxiv.org/abs/1711.09846)

Run N training runs in parallel with different hyperparameters. Periodically, the
worst performers copy weights from the best and mutate their hyperparameters (LR,
weight decay, batch size). Evolves an optimal schedule without designing one.

**Practicality**: Needs N GPUs running simultaneously. Not viable on a single T4,
but could work if we scale to multiple Container Apps job executions. Would need
shared checkpoint storage and a coordinator service.

---

### Hypergradient Descent
**Paper**: [Baydin et al. 2017](https://arxiv.org/abs/1703.04782)

Compute the gradient of the loss with respect to the LR itself. If increasing LR
would decrease loss, increase it; otherwise decrease it.

**Practicality**: Elegant but fragile. The meta-learning rate is another hyperparameter,
and CTC loss with Infinity spikes would make the hypergradient noisy. Would need
the Infinity-skip batches excluded from the meta-gradient computation.

---

### Cyclical Learning Rates / 1cycle
**Paper**: [Leslie Smith 2015](https://arxiv.org/abs/1506.01186)

Intentionally raise and lower the LR within each epoch. The "1cycle" policy warms
up to a max LR, then anneals to near-zero over training. PyTorch has `OneCycleLR`.

**Practicality**: Easy to implement. The LR range test (also Leslie Smith) could be
run as a short diagnostic job to find the optimal max LR before starting a full run.
Would replace the current cosine schedule in `Worker.cs`.

---

## Data Quality

### Infinity-Spike Sample Analysis
The training logs show ~1-3% of batches hit Infinity loss and get skipped. The
quarantine system catches some bad samples, but the skips suggest more remain.

**Idea**: Run a diagnostic pass over the full dataset with a frozen model checkpoint,
flag every sample that produces Infinity or loss > 2× the running average, and
pre-quarantine them before training. Could be a one-time Container Apps job.

### Curriculum Learning
Start training on shorter/cleaner samples (LibriSpeech) and gradually introduce
longer/noisier ones (People's Speech). The model learns clean patterns first,
then adapts to harder data.

---

## Architecture

### Gradient Accumulation
Currently batch size is fixed at 32. Gradient accumulation would allow an effective
batch size of 64 or 128 without more GPU memory. Larger effective batches smooth
out the noisy loss and may help with the Infinity spikes.

### Mixed Precision (FP16/BF16)
The Tesla T4 supports FP16 with tensor cores. Mixed precision would roughly halve
GPU memory usage and speed up training, allowing either larger batches or a bigger
model. TorchSharp supports `torch.cuda.amp` via autocast.

### Model Scaling
Current: d_model=256, 6 layers, d_ff=1024. The loss floor may be an architecture
capacity limit rather than an optimization issue. If per-step cosine plateaus at
~0.28-0.30, consider:
- d_model=384 or 512
- 8-12 layers
- This would need the T4's 16GB carefully — mixed precision first.
