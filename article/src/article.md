---
title: Naked Von Neumann: VN Entropy is Better and Faster for JEPA | Tear Labs
h1: Naked Von Neumann: VN Entropy is Better and Faster for JEPA
description: A controlled objective swap: replacing SIGReg with von Neumann entropy trains 3–6× faster and yields stronger frozen image representations.
og_title: Naked Von Neumann: VN Entropy is Better and Faster for JEPA
og_description: 3–6× fewer epochs, 2.15–4.62× less GPU time, higher on all eight frozen image readouts.
deck: Switching SigReg for Von Neumann Entropy regularization speeds up training by 3-6x and ends up higher on image tasks
authors: Lev Stambler
affiliation_name: Tear Labs
affiliation_url: https://tearlabs.ai/
published: July 27, 2026
canonical_url: https://research.tearlabs.ai/naked-vn/
citation_title: Naked Von Neumann: VN Entropy is Better and Faster for JEPA
citation_author: Stambler, Lev
citation_publication_date: 2026/07/27
citation_pdf_url: https://research.tearlabs.ai/naked-vn/naked-vn.pdf
citation_arxiv_id:
abstract: Joint-embedding predictive architectures avoid representational collapse through a regularizer; LeJEPA's SIGReg pushes projected features toward an isotropic Gaussian. In a controlled objective swap that keeps the encoder, MLP projector, augmentations, optimizer, and evaluations fixed, we replace SIGReg with a von Neumann entropy term over the normalized embeddings' Gram matrix plus pairwise view alignment. On CIFAR-10/ResNet-18 the VN objective reaches every shared frozen-accuracy threshold in 3–6× fewer epochs and 2.15–4.62× less GPU time, and finishes higher on all five frozen readouts. A three-seed ImageNet-100/ViT-S scale-up confirms the result: VN reaches the 14 jointly crossed thresholds in 1.87–3.82× less GPU time and finishes at 65.35% frozen ridge versus 51.51% for SIGReg. A projector ablation shows the MLP projector remains important for transfer. The objective family is I-VNE+/VNE's; the contribution is the controlled head-to-head against SIGReg measured as time-to-quality.
---

{{toc}}

## Introduction {#introduction}

A joint-embedding predictive architecture (JEPA)[@12][@13] is a form of self-supervised learning (SSL) which aims to learn a representation of its inputs without __any__ labeling. Rather than labels, JEPA simply requires multiple augmented views of each piece of data in the dataset.<sup class="fn"><a href="#fn-1">†</a></sup>
The goal is to learn a useful (and implicit) representation of the data.

Alignment alone is insufficient to learn a good representation. A model can cheat by mapping every input to one point, so all augmented views share the same representation.
To prevent this, LeJEPA[@1] and similar methods[@5][@6][@7] add SIGReg (or another regularizer), which pushes the projected features toward a chosen geometry. In SIGReg's case, that geometry is an isotropic Gaussian.

In this note we focus on the regularizer, though we also explore other simplifications to the JEPA objective.
We keep the encoder, MLP projector, augmentations, optimizer, and evaluations fixed, and change the loss applied to the projector outputs. The VN arm spreads the embeddings' spectral energy while aligning views; the SIGReg arm aligns views while pushing the raw embeddings toward an isotropic Gaussian.

The objective itself is not new. I-VNE+ (2022)[@2] and VNE (CVPR 2023)[@3] introduced the same family of losses, and I-VNE+ already trained it non-contrastively, using positive pairs without negatives. What we could not find was a direct comparison against SIGReg in a modern JEPA setup. That is the experiment we run here: matched protocols, separate tuning for each method, and a comparison based on time-to-quality. Concurrent JEPA work changes the target distribution[@14] rather than replacing it with a spectral objective.

Findings:

- CIFAR-10 / ResNet-18<sup class="fn"><a href="#fn-3">§</a></sup>: VN hits every shared frozen-accuracy threshold in 3–6× fewer epochs, 2.15–4.62× less GPU time.
- Final frozen readouts: VN higher on all five CIFAR readouts and all three Imagenette / ViT-S readouts (+13.1 ridge points there). 8/8 overall.
- ImageNet-100 / ViT-S, three seeds: VN reaches the 14 jointly crossed frozen thresholds in 1.87–3.82× less GPU time and finishes at 65.35% ridge / 65.72% kNN, versus 51.51% / 53.33% for SIGReg. Uncrossed cells remain censored.
- The MLP projector is not required to prevent collapse: we can apply VN regularization directly to the backbone and the model still trains. Removing it does cost ~4 points on CIFAR-10 and 12.5–15.6 points on CIFAR-100 transfer, so we keep the projector in the main recipe (Figure 9, appendix).

<p class="footnote" id="fn-1">† One can argue the augmentation function is still a supervised signal: it is chosen conditional on the data, encoding what should not matter about each input.</p>

<p class="footnote" id="fn-3">§ CIFAR-10[@15] is the standard small-image benchmark: 60,000 32×32 color photos in 10 classes (airplane, car, bird, …), 50k train / 10k test. CIFAR-100 is its companion set with 100 finer-grained classes; "CIFAR-100 transfer" trains readouts on CIFAR-100 labels over features that were learned on CIFAR-10 — a test of whether the features generalize beyond their pretraining distribution. ResNet-18[@16] is a standard small convolutional encoder (~11M parameters).</p>

## VN Entropy Objective {#objective}

Both arms share the pipeline in Figure 1. The only difference is the loss applied to the projector outputs.

{{fig-1}}

For VN, we stack the ℓ2-normalized projector outputs as rows of $U$ and form the trace-normalized Gram matrix. We then maximize its entropy while still aligning matched views:

$$\rho = \frac{UU^{\top}}{\operatorname{Tr}(UU^{\top})}, \qquad S(\rho) = -\operatorname{Tr}(\rho \log \rho) = -\sum_k \lambda_k \log \lambda_k$$

- Maximizing $S(\rho)$ pushes the nonzero eigenvalues toward a uniform distribution.
- Collapse puts all spectral mass in one eigenvalue, so the entropy gradient opposes it directly.
- $\exp S(\rho)$ is the effective rank[@4]: how many dimensions the representation uses. It is the main diagnostic in the geometry section.

SIGReg[@1] prevents collapse differently. It takes random 1-D projections of the raw projector outputs and pushes each projected distribution toward a standard Gaussian. The lower card of Figure 1 shows the picture.

VN asks for less. SIGReg specifies a target distribution, while VN only asks that the spectral energy of the Gram matrix be spread out. A VN win shows that the stronger target is not needed in these settings; it does not show that SIGReg's theory is wrong.

Figure 2 shows the mechanism: spread the vectors and the spectrum flattens, raising effective rank.

{{fig-2}}

**Prior work.** This objective belongs to the I-VNE+[@2] / VNE[@3] family: $UU^{\top}$ and the feature covariance share the same nonzero eigenvalues. Other second-order approaches to collapse include whitening[@5], Barlow Twins[@6], VICReg[@7], dimensional-collapse analysis[@8], maximum entropy coding[@9], the Vendi score[@10], and matrix information theory[@11]. With VN, we train directly on the rank diagnostic itself.

## Faster {#faster}

We start with CIFAR-10 / ResNet-18: three seeds per arm and 120 epochs. At 11 points during training, we freeze the model and evaluate it with a ridge probe and parameter-free cosine kNN.<sup class="fn"><a href="#fn-4">‖</a></sup> Each arm is tuned separately.

{{fig-3}}

- Epoch-1 ridge accuracy: VN 58.0 vs 46.0.
- VN passes SIGReg's final 120-epoch accuracy by epoch 20.
- All 24 paired threshold crossings favor VN: 3–6× in epochs, 2.15–4.62× in GPU seconds. A VN epoch costs ~31% more GPU time (the eigendecomposition).

{{fig-4}}

{{fig-5}}

One caveat: all of these numbers come from frozen-checkpoint evaluations. Online probes can behave differently, and we do not report them here.

<p class="footnote" id="fn-4">‖ Every readout keeps the encoder frozen and attaches the simplest possible classifier to its features. Ridge: a closed-form linear classifier with ℓ2 regularization. Linear probe: a linear classifier trained by gradient descent. kNN: label each test image by the majority vote of its k = 20 nearest training features under cosine similarity — no trained parameters at all, so it cannot flatter weak features through probe tuning. "Hitting a frozen-accuracy threshold" means a readout reaching a given accuracy.</p>

## Stronger {#stronger}

Final frozen readouts (Figure 6):

- CIFAR-10: ridge 91.1 vs 86.0, linear probe 92.1 vs 87.8, kNN 88.9 vs 84.4.
- CIFAR-100 transfer: kNN 39.0 vs 32.1, probe 46.0 vs 41.7.
- Imagenette / ViT-S<sup class="fn"><a href="#fn-5">¶</a></sup>: ridge 86.2 vs 73.1; both CIFAR-100 transfer readouts also higher.
- ImageNet-100 / ViT-S: ridge 65.35 vs 51.51 and kNN 65.72 vs 53.33 (three-seed means). On CIFAR-100 transfer, VN wins ridge 49.46 vs 45.67 while SIGReg wins kNN 34.85 vs 33.62.

{{fig-6}}

<p class="footnote" id="fn-5">¶ Imagenette[@17]: a 10-class subset of ImageNet (~13k higher-resolution photos of easily distinguished classes) curated by fast.ai. ViT-S[@18] is a small Vision Transformer (~22M parameters) — a second encoder family, checking the result is not ResNet-specific.</p>

## Geometry {#geometry}

We use three measurements of the frozen feature geometry.

{{backbone-map}}

**Explained variance** is the fraction of the covariance spectrum captured by the first two PCA axes, $\sum_{k \le 2} \lambda_k / \sum_k \lambda_k$. We include it because Figure 7 shows only those two axes: the number says how much of the full representation that picture contains.

**1-NN** labels each held-out image from its nearest training example in the full feature space. It has no fitted classifier, so the result reflects whether same-class examples are actually neighbours.

**Effective rank** summarizes how broadly variance is spread across dimensions. For normalized covariance or Gram eigenvalues $p_k = \lambda_k / \sum_j \lambda_j$,

$$\mathrm{erank} = \exp\!\left(-\sum_k p_k \log p_k\right)$$

The value is 1 when all variance lies on one axis and $d$ when it is shared equally across $d$ axes[@4]. This is the same quantity as $\exp S(\rho)$ in the objective section.

The projector and backbone ranks have different meanings. VN directly raises projector rank, so Figure 8a mainly checks that the loss behaves as intended. The backbone spectrum in Figure 8b is not optimized directly and is closer to the representation used downstream. Panel b gives both raw and ℓ2-normalized values because that choice materially changes SIGReg's rank.

{{fig-7}}

Measured PCA of frozen backbone features (Figure 7):

- Full-space 1-NN: VN 72.7 vs 66.3.
- VN's top two components explain less variance (8.8% vs 12.8%): the information sits in more dimensions, so 2-D plots undersell it.

Projector spectra from a separate audit (Figure 8a, 1,024 test images): VN effective rank 326.4 ± 2.3 of 512; SIGReg 38.9 ± 0.3.

{{fig-8}}

Panel b tracks backbone effective rank during training, under two definitions:

- Raw covariance: SIGReg falls to ~4 while its accuracy rises (a few directions carry nearly all variance); VN grows to 163.
- ℓ2-normalized features first: SIGReg 77, VN 178.


## Discussion {#discussion}

We did not find a paper that directly compares SIGReg with VN in a LeJEPA-style setup. I-VNE+ and VNE[@2][@3] introduced this VN objective before SIGReg[@1] existed, and LeJEPA does not test it. The new part here is the head-to-head, not the loss.

Both arms use the same encoder, MLP projector, augmentations, optimizer family, and frozen evaluations, and we tune each one separately. In all three image settings, VN reaches the same frozen accuracy in less GPU time and finishes higher.

The largest run here is ViT-S on ImageNet-100. We reused its learning rates from Imagenette instead of retuning them, and we did not test distributed training. We have not tested whether the result holds at LeJEPA's largest scales.

## Appendix {#appendix}

**Protocol.** CIFAR-10 / ResNet-18: 120 epochs, batch 512, three seeds per arm, two global and six local crops, frozen evaluation at 11 checkpoints (ridge, full linear probe, cosine kNN-20, CIFAR-100 transfer probes at selected checkpoints). Imagenette / ViT-S: same conventions, three seeds. Tuned settings: SIGReg lr 0.001, λ 0.02; VN lr 0.01. GPU seconds measured per epoch on the training device.

**Objective details.**

The VN arm combines pairwise view alignment with normalized spectral entropy:

$$\mathcal{L}_{\mathrm{VN}} = \mathbb{E}_{i<j}\!\left[\, 1 - \cos(u_i, u_j) \,\right] - \beta \, \frac{S(\rho)}{\log r}$$

SIGReg combines its invariance term with the Epps–Pulley sliced normality statistic:

$$\mathcal{L}_{\mathrm{SIGReg}} = (1 - \lambda)\, \mathcal{L}_{\mathrm{inv}} + \lambda \, T_{\mathrm{EP}}$$

For random unit directions $a$, $T_{\mathrm{EP}}$ compares the projected embeddings' empirical characteristic function with that of a standard Gaussian:

$$T_{\mathrm{EP}} = \mathbb{E}_{a}\!\left[ \int \big|\, \hat{\varphi}_{a}(t) - e^{-t^{2}/2} \big|^{2}\, w(t)\, dt \right], \qquad \hat{\varphi}_{a}(t) = \tfrac{1}{n} \textstyle\sum_{j} e^{\, i t\, a^{\top} z_{j}}$$

Backpropagation through `torch.linalg.eigvalsh` uses a closed-form backward, not differentiation through the solver. Hellmann–Feynman gives $\partial \lambda_i / \partial A = q_i q_i^{\top}$, hence $\partial L / \partial A = Q\, \mathrm{diag}(\partial L / \partial \lambda)\, Q^{\top}$. Eigengap factors $1/(\lambda_i - \lambda_j)$ only enter eigenvector derivatives, so a spectral function such as $S(\rho)$ remains differentiable at crossings; near-zero eigenvalues are clamped before the $\log$.

**Projector ablation (the "naked" in the title).** VN keeps training when we remove the MLP projector and apply the loss directly to the backbone features. Quality drops, though (Figure 9): ~4 points in-domain (p100 85.9 vs 90.2, kNN 83.1 vs 87.1) and far more on transfer (CIFAR-100 kNN 36.3 vs 48.8, probe 42.6 vs 58.2). The projector seems to be part of what makes the features transfer, so it stays in the recipe for both arms.

{{fig-9}}

**Scale confirmation.** We repeated the matched objective swap on ImageNet-100, a 13.4× data scale-up using the same ViT-S/16 recipe: two 224px global plus six 96px local crops, batch 320, AdamW, three seeds per arm, and 80 epochs on A40 GPUs. We transferred the independently selected Imagenette learning rates (VN 8e-4; SIGReg 1e-3) without an ImageNet-100 retune. VN finishes at 65.35 ± 0.22% frozen ridge and 65.72 ± 0.07% kNN, versus 51.51 ± 1.98% and 53.33 ± 2.13%. Across the 14 seed/threshold pairs crossed by both arms, SIGReg/VN GPU-time ratios range from 1.87× to 3.82×. Figure 10 retains uncrossed thresholds as explicit lower bounds; it never imputes a crossing.

{{fig-10}}

**Data.** Every number and figure on this page is read from `data/results.json`, generated from the committed per-run CSVs. The build fails if headline claims drift from the raw data.

Experiment folders: [CIFAR-10 objective swap](https://github.com/tear-labs/nakedvn-experiments/tree/main/experiments/Exp1--cifar-vn-objective-swap), [Imagenette / ViT-S](https://github.com/tear-labs/nakedvn-experiments/tree/main/experiments/Exp19--imagenette-vit-gpu-pipeline), [projector-spectrum audit](https://github.com/tear-labs/nakedvn-experiments/tree/main/experiments/Exp29--sigreg-distribution-audit), [measured 2-D geometry](https://github.com/tear-labs/nakedvn-experiments/tree/main/experiments/Exp30--measured-2d-geometry), [projector ablation](https://github.com/tear-labs/nakedvn-experiments/tree/main/experiments/Exp3--projector-removal-ablation), and [ImageNet-100 / ViT-S](https://github.com/tear-labs/nakedvn-experiments/tree/main/experiments/Exp31--imagenet100-vit-time-to-quality). Each folder contains the protocol, code, collected runs, and `RESULTS.md`.

{{provenance}}

**Citing this note.** Code and data: [github.com/tear-labs/nakedvn-experiments](https://github.com/tear-labs/nakedvn-experiments). A [PDF snapshot](naked-vn.pdf) is also available; this page is the primary version.

<pre class="bibtex"><code>@techreport{Stambler_Naked_Von_Neumann_2026,
  author = {Stambler, Lev},
  institution = {Tear Labs},
  month = jul,
  note = {arXiv ID pending; add an identifiers entry (type: other, value: arXiv:NNNN.NNNNN) once announced.},
  title = {&#123;Naked Von Neumann: VN Entropy is Better and Faster for JEPA&#125;},
  url = {https://research.tearlabs.ai/naked-vn/},
  year = {2026}
}</code></pre>

## References {#references}

1. Balestriero, R. and LeCun, Y. [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544). arXiv:2511.08544, 2025.
2. Kim, J. and Rhee, W. [Mutual Information Estimation as a Difference of Entropies for Unsupervised Representation Learning](https://openreview.net/forum?id=J7FaSJw-xCM) (I-VNE+). OpenReview, 2022 (withdrawn ICLR submission).
3. Kim, J., Kang, S., Hwang, D., Shin, J., and Rhee, W. [VNE: An Effective Method for Improving Deep Representation by Manipulating Eigenvalue Distribution](https://openaccess.thecvf.com/content/CVPR2023/html/Kim_VNE_An_Effective_Method_for_Improving_Deep_Representation_by_Manipulating_CVPR_2023_paper.html). CVPR 2023. [Code](https://github.com/jaeill/CVPR23-VNE).
4. Garrido, Q., Balestriero, R., Najman, L., and LeCun, Y. [RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank](https://arxiv.org/abs/2210.02885). ICML 2023.
5. Ermolov, A., Siarohin, A., Sangineto, E., and Sebe, N. [Whitening for Self-Supervised Representation Learning](https://proceedings.mlr.press/v139/ermolov21a.html). ICML 2021.
6. Zbontar, J., Jing, L., Misra, I., LeCun, Y., and Deny, S. [Barlow Twins: Self-Supervised Learning via Redundancy Reduction](https://proceedings.mlr.press/v139/zbontar21a.html). ICML 2021.
7. Bardes, A., Ponce, J., and LeCun, Y. [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://openreview.net/forum?id=xm6YD62D1Ub). ICLR 2022.
8. Jing, L., Vincent, P., LeCun, Y., and Tian, Y. [Understanding Dimensional Collapse in Contrastive Self-Supervised Learning](https://arxiv.org/abs/2110.09348). ICLR 2022.
9. Liu, X., Wang, Z., Li, Y., and Wang, S. [Self-Supervised Learning via Maximum Entropy Coding](https://proceedings.neurips.cc/paper_files/paper/2022/hash/dc709714c52b35f2f34aca2a92b06bc8-Abstract-Conference.html). NeurIPS 2022.
10. Friedman, D. and Dieng, A.&nbsp;B. [The Vendi Score: A Diversity Evaluation Metric for Machine Learning](https://arxiv.org/abs/2210.02410). TMLR 2023.
11. Zhang, Y., Tan, Z., Yang, J., Huang, W., and Yuan, Y. [Matrix Information Theory for Self-Supervised Learning](https://arxiv.org/abs/2305.17326). arXiv:2305.17326, 2023.
12. LeCun, Y. [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf). OpenReview, 2022.
13. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., and Ballas, N. [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (I-JEPA). CVPR 2023.
14. Kuang, Y., Dagade, Y., Rudner, T.&nbsp;G.&nbsp;J., Balestriero, R., and LeCun, Y. [Rectified LpJEPA: Joint-Embedding Predictive Architectures with Sparse and Maximum-Entropy Representations](https://arxiv.org/abs/2602.01456). arXiv:2602.01456, 2026.
15. Krizhevsky, A. [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf). Technical report, University of Toronto, 2009.
16. He, K., Zhang, X., Ren, S., and Sun, J. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR 2016.
17. Howard, J. [Imagenette](https://github.com/fastai/imagenette). fast.ai dataset release, 2019.
18. Dosovitskiy, A., et&nbsp;al. [An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929). ICLR 2021.
