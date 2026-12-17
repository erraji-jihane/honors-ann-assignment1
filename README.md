# Random-label memorization on a CIFAR-10 subset

Replication study of Zhang et al., *Understanding deep learning requires rethinking
generalization* (ICLR 2017, [arXiv:1611.03530](https://arxiv.org/abs/1611.03530)).

## Run

```
pip install -r requirements.txt
python replication.py          # full experiment, GPU recommended
python plot.py                 # figures/ and figures/summary.md
```

On Windows with an NVIDIA GPU, double-click `run_gpu.bat` to do all of this.

`python replication.py --quick` is a short check that the code runs. It writes to
`results_quick/` and is too short to show memorization.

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

See `START_HERE.txt` for step-by-step instructions. `results_quick/` and `figures_quick/` hold
the short code check only (2,000 images, 15 epochs); do not use them as results.
