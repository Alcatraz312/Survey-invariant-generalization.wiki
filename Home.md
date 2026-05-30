Welcome to the Survey-invariant-generalization wiki!

# Introduction 
Large-scale stellar spectroscopic surveys such as the Sloan Digital Sky
Survey (SDSS) and the Large Sky Area Multi-Object Fiber Spectroscopic
Telescope (LAMOST) differ significantly in their instrumental
configurations, spectral resolutions, and flux calibration strategies.
Models trained on one survey typically learn representations that are
entangled with survey-specific instrumental signatures, limiting their
applicability across instruments. This work investigates whether a
Variational Autoencoder (VAE) trained exclusively on SDSS stellar spectra
can produce a latent representation that generalises to LAMOST without
any retraining --- a cross-survey transfer problem that, to the
best of our knowledge, has not been systematically studied for stellar
spectroscopy before.

A multitask architecture is developed in which a shared VAE encoder feeds
three simultaneous downstream heads for spectral reconstruction,
atmospheric parameter regression ($T_{\text{eff}}$, $\log g$,
$[\text{Fe/H}]$), and MK spectral classification. The four loss components
are balanced using homoscedastic uncertainty weighting. The architecture
is trained on 21,934 SDSS stars spanning all seven MK classes and
evaluated on 20,000 LAMOST stars across 15 independent experimental runs.

Three hypotheses are tested. The first hypothesis which states that the latent space
generalises to LAMOST, is strongly supported: LAMOST reconstruction
MAE ($0.163 \pm 0.003$) is lower than SDSS ($0.193 \pm 0.004$) across
all seeds, with a Wilcoxon signed-rank test returning $p = 1.0$. Second hypothesis
 states that latent dimensions retain statistically significant correlations
with atmospheric parameters on LAMOST. It is supported for all three
parameters, with Spearman correlation retention of $166.9\%$, $97.2\%$,
and $108.6\%$ for $T_{\text{eff}}$, $\log g$, and $[\text{Fe/H}]$
respectively. The last hypothesis, which states that the framework outperforms baseline
models, is not supported for regression, attributed to systematic label
shift between the SSPP and LASP parameter pipelines rather than latent
space degradation. MK classification achieves $72\%$ accuracy on LAMOST
zero-shot transfer.

The results demonstrate that the encoder learns physically meaningful,
survey-invariant representations, with transfer performance following
a physical hierarchy governed by Wien's displacement law --- temperature
transfers best because it is encoded in the broadband spectral continuum,
while gravity and metallicity require finer-grained line measurements that
are more sensitive to instrumental differences.