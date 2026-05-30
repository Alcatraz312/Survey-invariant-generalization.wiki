# Methodology

This page describes the full methodology of the project — the multitask 
architecture, the variational autoencoder, the downstream task heads, the 
loss aggregation strategy, and the training procedure.

---

## Overview

The core idea is straightforward: train a Variational Autoencoder on SDSS 
stellar spectra and test whether the learned latent representation generalises 
to LAMOST without any retraining. The architecture jointly optimises three 
objectives simultaneously from a single shared encoder — spectral 
reconstruction, atmospheric parameter regression, and MK spectral 
classification. This is the multitask learning framework.

The pipeline has four stages:

1. Data from both surveys is placed onto a common wavelength grid and preprocessed
2. A multitask VAE is trained end-to-end on SDSS data
3. The trained model is applied zero-shot to LAMOST — no weights are updated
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