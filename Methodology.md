# Methodology

This page describes the full methodology of the project — the multitask 
architecture, the variational autoencoder, the downstream task heads, the 
loss aggregation strategy, and the training procedure.

---

## Overview

The core idea is straightforward: train a Variational Autoencoder on SDSS 
stellar spectra and test whether the learned latent representation generalises 
to LAMOST without any retraining. The architecture jointly optimises three 
objectives simultaneously from a single shared encoder - spectral 
reconstruction, atmospheric parameter regression, and MK spectral 
classification. This is the multitask learning framework.

The pipeline has four stages:

1. Data from both surveys is placed onto a common wavelength grid and preprocessed
2. A multitask VAE is trained end-to-end on SDSS data
3. The trained model is applied zero-shot to LAMOST, no weights are updated
4. Outputs are collected and evaluated against ground truth labels

---

## Multitask Learning

Multitask learning (MTL) trains a single model on multiple related tasks 
simultaneously using a shared representation. Rather than training three 
separate models for reconstruction, regression, and classification, a single 
shared encoder processes every spectrum and feeds its output into all three 
task heads at once.

The motivation here is physical — temperature, surface gravity, metallicity, 
and spectral class are all manifestations of the same underlying stellar 
physics. Training on all three simultaneously forces the encoder to learn 
a representation consistent with all of these physical relationships at once, 
rather than overfitting to any single prediction objective.

This is especially important for cross-survey transfer. A single-task 
reconstruction model might learn to compress spectra efficiently but encode 
SDSS-specific calibration artifacts in the process. By jointly optimising 
reconstruction, regression, and classification, the only representations 
that satisfy all three objectives well are those that capture genuine stellar 
physics rather than instrumental patterns.

The architecture follows the hard parameter sharing approach — hidden layers 
are shared between all tasks, while task-specific output heads branch off 
from the shared representation.

---

## Variational Autoencoder

### Background

Standard autoencoders learn compressed latent representations by minimising 
reconstruction loss, but the latent space can be unstructured and 
discontinuous — nearby points in latent space do not necessarily correspond 
to physically similar inputs.

Variational Autoencoders (VAEs) address this by imposing a probabilistic 
structure on the latent space. Rather than mapping each input to a single 
point, the encoder outputs the parameters of a probability distribution over 
the latent space.

### Probabilistic Formulation

The VAE assumes observed data $x$ is generated from a latent variable $z$ 
through an intractable likelihood $p_\theta(x \mid z)$:

$$p(z) = \mathcal{N}(z;\, \mathbf{0}, \mathbf{I})$$

$$p_\theta(x \mid z) = \mathcal{N}(x;\, G_\theta(z),\, \sigma^2 \mathbf{I})$$

The true posterior $p_\theta(z \mid x)$ is intractable, so it is approximated 
by a variational distribution $q_\phi(z \mid x)$ parameterised by the encoder:

$$q_\phi(z \mid x) = \mathcal{N}(z;\, \mu_\phi(x),\, \sigma^2_\phi(x)\mathbf{I})$$

### Evidence Lower Bound (ELBO)

The VAE is trained by maximising the Evidence Lower BOund (ELBO):

$$\mathcal{L}(\theta, \phi;\, x) = \mathbb{E}_{q_\phi(z \mid x)}\left[\log p_\theta(x \mid z)\right] - D_{\text{KL}}\left(q_\phi(z \mid x) \,\|\, p(z)\right)$$

The first term is the **reconstruction objective** — it encourages accurate 
reconstruction of the input spectrum. The second term is the **KL divergence 
regulariser** — it penalises the approximate posterior for deviating from the 
standard Gaussian prior.

### KL Divergence

The KL divergence measures how far the approximate posterior $q_\phi(z \mid x)$ 
is from the prior $p(z)$:

$$D_{\text{KL}}\left(q_\phi(z \mid x) \,\|\, p(z)\right) = \mathbb{E}_{q(z)}\left[\log \frac{q_\phi(z \mid x)}{p(z)}\right]$$

For diagonal Gaussians this has a closed-form solution:

$$D_{\text{KL}} = \frac{1}{2} \sum_{j=1}^{128} \left(\mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2\right)$$

This term regularises the latent space by forcing the posterior toward the 
standard Gaussian prior, producing a smooth and continuous latent space where 
physically similar stars map to nearby regions.

In this work a fixed $\beta = 0.03$ is used to weight the KL term:

$$\mathcal{L} = \mathcal{L}_{\text{recon}} + \beta \cdot D_{\text{KL}}$$

A small $\beta$ gives the reconstruction objective enough room to dominate 
early in training before the regularisation pressure shapes the latent space.

### Reparameterisation Trick

Sampling directly from the latent distribution blocks gradient flow. The 
reparameterisation trick resolves this by rewriting the sample as a 
deterministic transformation:

$$z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \quad \epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

The randomness is contained entirely in $\epsilon$, which has no parameters 
to differentiate through. Gradients can therefore flow through $\mu$ and 
$\sigma$ normally during backpropagation.

---

## Architecture

### Encoder

Four fully connected layers with BatchNorm and ReLU at each step:

$$\mathbb{R}^{3800} \to \mathbb{R}^{2048} \to \mathbb{R}^{1024} \to \mathbb{R}^{512} \to \mathbb{R}^{256}$$

### Latent Space

Two separate linear projections from the 256-dimensional encoder output:

$$\mu = W_\mu h + b_\mu \in \mathbb{R}^{128}$$

$$\log \sigma^2 = W_\sigma h + b_\sigma \in \mathbb{R}^{128}$$

The latent mean $\mu$ is passed to the regression and classification heads. 
The sampled vector $z$ is passed to the decoder.

### Decoder

Five fully connected layers with ReLU activations — no BatchNorm in the 
decoder to avoid normalising away the absolute flux scale:

$$\mathbb{R}^{128} \to \mathbb{R}^{256} \to \mathbb{R}^{512} \to \mathbb{R}^{1024} \to \mathbb{R}^{2048} \to \mathbb{R}^{3800}$$

---

## Downstream Task Heads

### Reconstruction Head (Decoder)

The decoder reconstructs the input spectrum from the sampled latent vector 
$z$. The reconstruction loss is a Gaussian negative log-likelihood with a 
single learned global variance parameter $\log \hat{\sigma}_{\text{recon}}$:

$$\mathcal{L}_{\text{recon}} = \frac{1}{D} \sum_{i=1}^{D} \left(\log \hat{\sigma}_{\text{recon}} + \frac{(x_i - \hat{x}_i)^2}{2\hat{\sigma}^2_{\text{recon}}}\right)$$

where $D = 3800$ is the number of spectral pixels.

### Regression Head

Estimates $T_{\text{eff}}$, $\log g$, and $[\text{Fe/H}]$ from the latent 
mean $\mu$. A shared trunk compresses $\mu$ before branching into two 
parallel output layers:

$$\mathbb{R}^{128} \to \mathbb{R}^{128} \to \mathbb{R}^{64} \to \mathbb{R}^{32} \to \mu_{\text{reg}}, \log\sigma^2_{\text{reg}} \in \mathbb{R}^3$$

Each layer in the trunk uses BatchNorm, ReLU, and Dropout ($p = 0.1$). 
The loss is a heteroscedastic Gaussian negative log-likelihood:

$$\mathcal{L}_{\text{reg}} = \frac{1}{3} \sum_{k=1}^{3} \left(\log \sigma^2_{\text{reg},k} + \frac{(y_k - \mu_{\text{reg},k})^2}{\sigma^2_{\text{reg},k}}\right)$$

This formulation lets the model express uncertainty per parameter — 
$[\text{Fe/H}]$ predictions typically carry higher learned variance than 
$T_{\text{eff}}$ predictions, reflecting the weaker spectral signal for 
metallicity.

### Classification Head

Classifies the input into one of seven MK spectral classes 
(O, B, A, F, G, K, M) from the latent mean $\mu$:

$$\mathbb{R}^{128} \to \mathbb{R}^{64} \to \mathbb{R}^{7}$$

Two layers with a single ReLU in between — deliberately shallow since 
MK classification is a coarser task than parameter regression and the 
latent space is already well-organised by the VAE objective. The loss 
is standard categorical cross-entropy:

$$\mathcal{L}_{\text{cls}} = -\sum_{k=1}^{7} y_k \log \hat{p}_k$$

---

## Loss Aggregation

Four losses must be combined into a single scalar: reconstruction, KL 
divergence, regression, and classification. These operate on very different 
numerical scales, so naive summation gives whichever loss is largest an 
outsized influence on the gradient.

This work uses **uncertainty weighted aggregation** following 
Kendall et al. (2018), which assigns a learnable scalar uncertainty 
parameter to each task:

$$\mathcal{L} = \frac{1}{2}e^{-\log\hat{\sigma}_{\text{recon}}}\mathcal{L}_{\text{recon}} + \frac{1}{2}\log\hat{\sigma}_{\text{recon}} + \beta \cdot D_{\text{KL}} + \frac{1}{2}e^{-\log\hat{\sigma}_{\text{reg}}}\mathcal{L}_{\text{reg}} + \frac{1}{2}\log\hat{\sigma}_{\text{reg}} + \frac{1}{2}e^{-\log\hat{\sigma}_{\text{cls}}}\mathcal{L}_{\text{cls}} + \frac{1}{2}\log\hat{\sigma}_{\text{cls}}$$

The three log-uncertainty parameters are initialised to zero and learned 
freely during training. Tasks with higher uncertainty automatically 
contribute less to the gradient. No manual weight tuning is needed.

---

## Training

### Optimiser

Adam with two separate learning rate groups:

| Parameter Group | Learning Rate |
|---|---|
| Encoder, latent layers, task heads | $3 \times 10^{-4}$ |
| Decoder, reconstruction log-variance | $1 \times 10^{-4}$ |

The decoder uses a lower learning rate to stabilise reconstruction early 
in training while allowing the encoder and task heads to adapt faster.

### Gradient Clipping

Global $\ell_2$ gradient clipping with `max_norm = 1.0` prevents occasional 
large gradient spikes from destabilising training.

### Learning Rate Scheduling

`ReduceLROnPlateau` monitors validation loss and reduces both learning rates 
by a factor of 10 when no improvement is seen for 10 consecutive epochs. 
Minimum learning rate floor: $10^{-5}$.

### Weight Initialisation

- Linear layers: Kaiming–He initialisation with `nonlinearity='relu'`
- BatchNorm layers: $\gamma = 1$, $\beta = 0$ (standard starting values)

### Training Duration

200 epochs per seed, batch size 256, across 15 independent random seeds.

---

## Hyperparameter Selection

Bayesian optimisation using Optuna with a multi-objective criterion 
minimising both validation regression loss and validation classification 
loss simultaneously. 15 trials, 70 epochs per trial.

| Hyperparameter | Selected Value |
|---|---|
| Latent dimension | 128 |
| KL weight $\beta$ | 0.03 |
| Batch size | 256 |
| LR scheduler patience | 10 |
| Task learning rate | $3 \times 10^{-4}$ |
| Reconstruction learning rate | $1 \times 10^{-4}$ |
| Loss aggregation | Uncertainty weighting |
| Max epochs | 200 |

---

## Transfer to LAMOST

Once training is complete the model is placed in evaluation mode and applied 
directly to LAMOST without any modification. No weights are updated, no 
fine-tuning is performed, and no LAMOST-specific adaptation of any kind is 
applied. The preprocessing pipeline ensures LAMOST spectra arrive at the 
model in the same normalised, resampled format as SDSS spectra — 3800 pixels 
on a common wavelength grid, flux normalised at 5550 Å.

Seven arrays are saved per survey per seed for downstream analysis:

| Array | Shape | Description |
|---|---|---|
| `sdss_preds_reg.npy` / `lamost_preds_reg.npy` | (N, 3) | Predicted atmospheric parameters |
| `sdss_true_reg.npy` / `lamost_true_reg.npy` | (N, 3) | Ground truth parameters |
| `sdss_preds_cls.npy` / `lamost_preds_cls.npy` | (N,) | Predicted class indices |
| `sdss_true_cls.npy` / `lamost_true_cls.npy` | (N,) | True class indices |
| `sdss_latent_mu.npy` / `lamost_latent_mu.npy` | (N, 128) | Latent mean vectors |
| `sdss_x_hat.npy` / `lamost_x_hat.npy` | (N, 3800) | Reconstructed spectra |
| `sdss_flux.npy` / `lamost_flux.npy` | (N, 3800) | Original normalised flux |