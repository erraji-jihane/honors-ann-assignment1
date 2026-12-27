# Random-label memorization on a CIFAR-10 subset

Replication study of Zhang et al., *Understanding deep learning requires rethinking
generalization* (ICLR 2017, [arXiv:1611.03530](https://arxiv.org/abs/1611.03530)), done for
the honors track of an Artificial Neural Networks course (December 2026).

**Question:** can a small CNN reach 100% training accuracy on images whose labels are pure
noise, and do dropout and weight decay stop it?

**Answer: yes, and no.** With every label replaced by a random class, the network still fits
the whole training set (100% train accuracy by epoch ~40), while test accuracy stays at chance
(9.4%). Memorizing noise takes about twice as long as learning real labels (39 vs 21 epochs).
Dropout and L2 slow memorization down (73 epochs with both) but never prevent it.

![Loss, training accuracy and test accuracy for true, 50% corrupted and random labels](figures/fig1_baseline.png)

| Labels | Train acc | Test acc | Epochs to 99% train acc |
|---|---|---|---|
| True labels | 1.000 | 0.646 ± 0.003 | 21 |
| 50% corrupted | 1.000 | 0.361 ± 0.003 | 32 |
| Random labels | 1.000 | 0.094 ± 0.000 | 39 |
| Random labels + dropout + L2 | 1.000 | 0.096 ± 0.002 | 73 |

Mean ± std over 3 seeds, no regularization unless stated. All 12 settings:
[figures/summary.md](figures/summary.md); regularizer curves:
[figures/fig2_regularizers.png](figures/fig2_regularizers.png).

## Run

```
pip install -r requirements.txt
python replication.py          # full experiment, GPU recommended
python plot.py                 # figures/ and figures/summary.md
```

On Windows with an NVIDIA GPU, double-click `run_gpu.bat` to do all of this.

`python replication.py --quick` is a short check that the code runs (2,000 images,
15 epochs). It writes to `results_quick/` and is too short to show memorization.

## Setup

- Data: 800 training images per class (8,000 total), full 10,000-image test set
- Model: 3 convolution layers (64, 128, 256) and a 512-unit hidden layer
- Training: SGD, learning rate 0.01, momentum 0.9, batch 128, 100 epochs, 3 seeds
- Label corruption: each label is replaced, with probability p, by a uniform random
  class; p = 0, 0.5, 1
- Regularizers: none, dropout 0.5, L2 (weight decay 5e-4), both

## Differences from the paper

- A small CNN instead of the paper's Inception, AlexNet and MLPs
- A training subset instead of all 50,000 images
- Full 32x32 images with per-channel normalization, not 28x28 crops with per-image whitening
- Constant learning rate, no decay
