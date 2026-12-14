---
layout: post
title: An Introduction to Gaussian Processes
date: 2026-12-13 12:00:00
description: "An introduction to Gaussian processes covering kernels, the predictive equations, marginal likelihood training and Bayesian model selection, adapted from my PhD thesis."
tags: ["Gaussian Processes"]
categories: Research
thumbnail: assets/img/gp_sqexp_small_length.png
thumbnail_alt: "Functions drawn from a Gaussian process with a squared exponential kernel and a small lengthscale"
giscus_comments: true
---

> This post is adapted, with minor edits, from Section 2.1 of my PhD thesis, [Gaussian Processes at Extreme Lengthscales: From Molecules to Black Holes](https://www.repository.cam.ac.uk/items/af055887-133e-40b0-a2c5-cf24835a6698) (University of Cambridge, 2023). The figures are reproduced from the thesis. The companion post, [An Introduction to Bayesian Optimisation]({% post_url 2026-12-13-bayesian-optimisation %}), is adapted from Section 2.2.

## Gaussian Processes

In the context of machine learning, a Gaussian process (GP) is a Bayesian nonparametric model for functions. GPs are attractive models when limited data is available, a setting common to many areas of the natural sciences, with even notable deep learning experts voicing a preference for GPs in the small data regime ([Bengio, 2011](https://www.quora.com/What-are-some-advantages-of-using-Gaussian-Process-Models-vs-Neural-Networks)). Furthermore, GPs possess several important properties for the applications considered in my thesis:

1. **Bayesian optimisation:** GPs have few hyperparameters that need to be determined by hand which lends itself well to the repeated surrogate model hyperparameter optimisation required by Bayesian optimisation.
2. **Astronomical time series:** For astronomical time series, where noise processes are often well understood, it is possible to incorporate this knowledge into the design of the GP model.
3. **Molecules:** GPs maintain uncertainty estimates over molecular property values through exact Bayesian inference. Uncertainty estimates are particularly important when prioritising molecules for screening experiments.

For readers who are new to GPs, the interactive article of [Görtler et al. (2019)](https://distill.pub/2019/visual-exploration-gaussian-processes/) is a useful companion to this post. The article provides a playground in which the kernel, the kernel hyperparameters and the observed data points can be varied in order to see the effect on the GP prior and the GP posterior.

A Gaussian process may be defined as a collection of random variables, any finite subset of which have a joint Gaussian distribution ([Rasmussen and Williams, 2006](https://gaussianprocess.org/gpml/)). In the cases considered here, the random variables represent the value of the function $$f(\mathbf{x})$$ at location $$\mathbf{x}$$. A stochastic process $$f$$ that follows a GP is written as

$$
f(\mathbf{x}) \sim \mathcal{GP}\big(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x'})\big). \tag{1}
$$

The inputs to the GP may be scalars (e.g. time points in an astronomical time series) or vectors (e.g. molecular representations). In the current presentation we assume vector inputs $$\mathbf{x} \in \mathbb{R}^d$$ and we seek to perform Bayesian inference over the latent function $$f$$ that represents the mapping between the inputs $$\{\mathbf{x_1}, \dotsc , \mathbf{x_N}\}$$ and their function values $$\{f(\mathbf{x_1}), \dotsc , f(\mathbf{x_N})\}$$. The GP is characterised by a mean function,

$$
m(\mathbf{x}) = \mathbb{E}[f(\mathbf{x})], \tag{2}
$$

and a covariance function

$$
k(\mathbf{x}, \mathbf{x'}) = \mathbb{E}[(f(\mathbf{x}) - m(\mathbf{x}))(f(\mathbf{x'}) - m(\mathbf{x'}))]. \tag{3}
$$

In the absence of prior information on trends in the data, the mean function is typically set to zero following standardisation of the outputs. Standardisation, in this case refers to the common practice of subtracting the mean and dividing by the standard deviation of the data when fitting the GP in order to facilitate the identification of appropriate hyperparameters ([Murray, 2008](https://homepages.inf.ed.ac.uk/imurray2/teaching/08gp_slides.pdf)). The standardisation is reversed once the fitting procedure is complete in order to obtain predictions on the original scale of the data. $$m(\mathbf{x}) \equiv \mathbf{0}$$ will be assumed henceforth for the sake of the current presentation. The covariance function computes the pairwise covariance between two random variables (function values). In the GP literature, the covariance function is commonly referred to as the kernel. Informally, the kernel is responsible for determining the properties of the functions which the GP is capable of fitting e.g. smoothness and periodicity. The inductive bias created by the choice of kernel is an important consideration in GP modelling.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/gp_sqexp_small_length.png" class="img-fluid rounded" zoomable=true alt="Functions drawn from a Gaussian process with a squared exponential kernel and a small lengthscale" caption="(a) SQE small lengthscale" %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/gp_sqexp_long_length.png" class="img-fluid rounded" zoomable=true alt="Functions drawn from a Gaussian process with a squared exponential kernel and a large lengthscale" caption="(b) SQE large lengthscale" %}
    </div>
</div>
<div class="caption">
    Figure 1: GPs with small and large lengthscales.
</div>

### Kernels

The most widely-known kernel is the squared exponential (SQE) or radial basis function (RBF) kernel,

$$
k_{\text{SQE}}(\mathbf{x}, \mathbf{x'}) = \sigma_{f}^2 \exp\bigg(\frac{-\lVert\mathbf{x} - \mathbf{x'}\rVert^{2}}{2\ell^2}\bigg), \tag{4}
$$

where $$\lVert\cdot\rVert$$ is the Euclidean norm, $$\sigma_{f}^2$$ is the signal amplitude hyperparameter (vertical lengthscale) and $$\ell$$ is the (horizontal) lengthscale hyperparameter. Although Equation (4) is written with a single lengthscale shared across dimensions, for multidimensional input spaces it is possible to optimise a lengthscale per dimension. We will adopt the notation of $$\theta$$ to represent the set of kernel hyperparameters. An illustration of GPs with different lengthscales is given in Figure 1. It has been argued by [Stein (1999)](https://doi.org/10.1007/978-1-4612-1494-6) that the smoothness assumptions of the SQE kernel are unrealistic for many physical processes. As such, kernels such as the Matérn,

$$
k_{\text{Matérn}}(\mathbf{x}, \mathbf{x'}) = \frac{2^{1-\nu}}{\Gamma(\nu)}\bigg(\frac{\sqrt{2\nu}\,\lVert\mathbf{x} - \mathbf{x'}\rVert}{\ell}\bigg)^\nu K_{\nu}\bigg(\frac{\sqrt{2\nu}\,\lVert\mathbf{x} - \mathbf{x'}\rVert}{\ell}\bigg), \tag{5}
$$

are more commonly seen in the machine learning literature. Here $$K_{\nu}$$ is a modified Bessel function of the second kind, $$\Gamma$$ is the gamma function and $$\nu$$ is a non-negative hyperparameter of the kernel which is typically taken to be either $$\frac{3}{2}$$ or $$\frac{5}{2}$$ ([Rasmussen and Williams, 2006](https://gaussianprocess.org/gpml/)). The lengthscale hyperparameter $$\ell$$ can be thought of loosely as a decay coefficient for the covariance between inputs as they become increasingly far apart in the input space; the further apart the inputs are, the less correlated they will be. The rational quadratic (RQ) kernel is defined as

$$
k_{\text{RQ}}(\mathbf{x}, \mathbf{x'}) = \bigg(1 + \frac{\lVert\mathbf{x} - \mathbf{x'}\rVert^{2}}{2\alpha\ell^2}\bigg)^{-\alpha}, \tag{6}
$$

where $$\alpha, \ell > 0$$. The RQ kernel can be viewed as a scale mixture of SQE kernels with different characteristic lengthscales. A comparison of the functions drawn from GPs with SQE and Matérn $$\frac{5}{2}$$ kernels is given in Figure 2. The aforementioned kernels are defined over continuous input spaces. For discrete input spaces such as molecular representations it is necessary to define bespoke kernels.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/gp_sqexp_small_length.png" class="img-fluid rounded" zoomable=true alt="Functions drawn from a Gaussian process with a squared exponential kernel" caption="(a) SQE" %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/gp_matern52_small_length.png" class="img-fluid rounded" zoomable=true alt="Functions drawn from a Gaussian process with a Matérn 5/2 kernel" caption="(b) Matérn 5/2" %}
    </div>
</div>
<div class="caption">
    Figure 2: A comparison of the SQE and Matérn 5/2 kernels.
</div>

### Predictions

To obtain the predictive equations of GP regression, a mean function $$m(\mathbf{x}) \equiv \mathbf{0}$$ and kernel $$k$$ are specified and a GP prior $$p$$ is placed over $$f$$,

$$
p(f(\mathbf{x}) \mid \theta) = \mathcal{GP}\big(\mathbf{0}, K_{\theta}(X, X')\big). \tag{7}
$$

The notation $$K_{\theta}(X, X')$$ denotes a kernel matrix with entries $$[K]_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$$ and the subscript notation is chosen to indicate the dependence on the set of hyperparameters $$\theta$$ (e.g. the signal variance $$\sigma_f$$ and lengthscale $$\ell$$ in Equation (4)). We suppress the explicit dependence on $$\theta$$ in the subsequent notation. It is also necessary to specify a likelihood function

$$
p(y_i \mid f(\mathbf{x}_i)), \tag{8}
$$

which depends on $$f(\mathbf{x}_i)$$ only and is typically taken to be Gaussian i.e. $$p(y_i \mid f(\mathbf{x}_i)) = \mathcal{N}(y_i \mid f(\mathbf{x}_i), \sigma_y^2)$$. The noise level $$\sigma_y^2$$ is most frequently assumed to be homoscedastic, i.e. constant across the input domain. Heteroscedastic (input-dependent) noise may be considered by introducing a dependence $$\sigma_y^2(\mathbf{x})$$. The interpretation of $$y_i$$ is a noise-corrupted observation of the latent function $$f(\mathbf{x}_i)$$. Once data $$\{X, \mathbf{y}\}$$ has been observed, where $$X = \{\mathbf{x}_i\}_{i=1}^N$$ and $$\mathbf{y} = \{y_i\}_{i=1}^N$$, the joint prior distribution over the observations $$\mathbf{y}$$ and the predicted function values $$\mathbf{f}_*$$ at test locations $$X_*$$ may be written

$$
\begin{bmatrix}
    \mathbf{y} \\
    \mathbf{f_*} \\
\end{bmatrix}
\sim
\mathcal{N}
\bigg(0,
\begin{bmatrix}
    K(X, X) + \sigma_{y}^2 I & K(X, X_*) \\
    K(X_*, X) & K(X_*, X_*)
\end{bmatrix}
\bigg), \tag{9}
$$

where $$\mathcal{N}$$ is the multivariate Gaussian probability density function and $$I\sigma_{y}^2$$ represents the variance of iid Gaussian noise on the observation vector $$\mathbf{y}$$. The joint prior in Equation (9) may be conditioned on the observations through

$$
p(\mathbf{f_*} \mid \mathbf{y}) = \frac{p(\mathbf{f_*}, \mathbf{y})}{p(\mathbf{y})}, \tag{10}
$$

which enforces that the joint prior agrees with the observations $$\mathbf{y}$$. The posterior predictive distribution is then

$$
p(\mathbf{f_*} \mid X, \mathbf{y}, X_*) = \mathcal{N}\big(\mathbf{\bar{f}_*}, \text{cov}(\mathbf{f_*})\big), \tag{11}
$$

with predictive mean at test locations $$X_*$$,

$$
\mathbf{\bar{f}_*} = K(X_*, X)[K(X, X) + \sigma_{y}^2 I]^{-1} \mathbf{y}, \tag{12}
$$

and predictive uncertainty

$$
\text{cov}(\mathbf{f_*}) = K(X_*, X_*) - K(X_*, X)[K(X, X) + \sigma_{y}^2 I]^{-1} K(X, X_*). \tag{13}
$$

Analysing the form of this expression one may notice that the first term $$K(X_*, X_*)$$ in the expression for the predictive uncertainty $$\text{cov}(\mathbf{f_*})$$ may be viewed as the prior uncertainty and the second term $$K(X_*, X)[K(X, X) + \sigma_{y}^2 I]^{-1} K(X, X_*)$$ can be thought of as a subtractive factor that accounts for the reduction in uncertainty when observing the data points $$\mathbf{y}$$. An illustration is given in Figure 3 of the posterior predictive distribution updates following data observation.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/gp_post1.png" class="img-fluid rounded" zoomable=true alt="Gaussian process posterior after fitting one data point" %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/gp_post2.png" class="img-fluid rounded" zoomable=true alt="Gaussian process posterior after fitting two data points" %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/gp_post4.png" class="img-fluid rounded" zoomable=true alt="Gaussian process posterior after fitting four data points" %}
    </div>
</div>
<div class="caption">
    Figure 3: An illustration of the GP posterior update on fitting 1, 2 and 4 data points (blue). The posterior distribution encodes the distribution over possible functions that may explain the data.
</div>

### Training

An important objective function for training GPs is the log marginal likelihood or evidence ([MacKay, 1991](https://thesis.library.caltech.edu/25)),

$$
\log p(\mathbf{y} \mid X, \theta) = \underbrace{-\frac{1}{2} \mathbf{y}^{\top}(K_{\theta}(X, X) + \sigma_{y}^2I)^{-1} \mathbf{y}}_\text{encourages fit with data} \; \underbrace{-\frac{1}{2} \log \lvert K_{\theta}(X, X) + \sigma_{y}^2 I \rvert}_\text{controls model capacity} -\frac{N}{2} \log(2\pi). \tag{14}
$$

Here $$N$$ is the number of observations and $$\theta$$ again represents the set of kernel hyperparameters to be optimised under the objective. The two terms in the expression for the log marginal likelihood embody Occam's Razor ([Rasmussen and Ghahramani, 2001](https://proceedings.neurips.cc/paper/2000/hash/0950ca92a4dcf426067cfd2246bb5ff3-Abstract.html)) in their preference for selecting the simplest models that explain the data well as illustrated in Figure 4. The first term in Equation (14) penalises functions that do not fit the data adequately whereas the second term acts as a regulariser, disfavouring overly complex models. The negative log marginal likelihood (NLML) is the GP training objective for all experiments performed in the thesis.

<div class="row justify-content-center mt-3">
    <div class="col-8 col-sm-6 col-md-4 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/gp_occam.png" class="img-fluid rounded" zoomable=true alt="A narrow distribution for a simple model and a broad distribution for a complex model over the space of possible datasets" %}
    </div>
</div>

<div class="caption">
    Figure 4: An illustration of the Bayesian Occam's razor effect introduced by <a href="http://www.inference.phy.cam.ac.uk/mackay/itila/">MacKay (2003)</a>. If models are interpreted as probability distributions over observations y, the x-axis may be viewed as the space of possible datasets. The simple model (blue) explains datasets inside S well, but not outside. The complex model (red) explains datasets outside S better, but worse inside S. The probability density in S must be lower so as to explain the datasets outside S. Thus, if the dataset one wishes to model lies inside S, Occam's razor assigns preference to the simpler model.
</div>

### Bayesian Model Selection

One desirable property of GPs, and Bayesian models in general, is the ability to carry out hierarchical modelling ([MacKay, 1992](https://doi.org/10.1162/neco.1992.4.3.415)). The three tiers of the modelling hierarchy are:

1. Model Parameters
2. Model Hyperparameters
3. Model Structures

In the case of the nonparametric GP framework, model parameters do not have the same meaning as in parametric Bayesian models and are instead obtained from the posterior distribution over functions. Model hyperparameters consist of parameters of the kernel function such as signal amplitudes and lengthscales as well as the likelihood noise. At the level of model structures, the fit achieved by different kernels can be quantitatively assessed by comparing the values of the optimised NLML objective permitting Bayesian model selection. An important application of GPs in mathematical optimisation is considered in the companion post, [An Introduction to Bayesian Optimisation]({% post_url 2026-12-13-bayesian-optimisation %}).

## How to Cite

If this material is useful in your own work, please cite the thesis:

{% raw %}

```bibtex
@phdthesis{griffiths2023gaussian,
  title  = {{G}aussian Processes at Extreme Lengthscales:
            From Molecules to Black Holes},
  author = {Griffiths, Ryan-Rhys},
  school = {University of Cambridge},
  year   = {2023},
  doi    = {10.17863/CAM.93643},
  url    = {https://www.repository.cam.ac.uk/items/af055887-133e-40b0-a2c5-cf24835a6698}
}
```

{% endraw %}

## References

- Bengio, Y. (2011). [What are some advantages of using Gaussian process models vs neural networks?](https://www.quora.com/What-are-some-advantages-of-using-Gaussian-Process-Models-vs-Neural-Networks) Quora.
- Görtler, J., Kehlbeck, R. and Deussen, O. (2019). [A visual exploration of Gaussian processes](https://distill.pub/2019/visual-exploration-gaussian-processes/). Distill, 4(4), e17.
- MacKay, D. J. C. (1991). [Bayesian Methods for Adaptive Models](https://thesis.library.caltech.edu/25). PhD thesis, California Institute of Technology.
- MacKay, D. J. C. (1992). [Bayesian interpolation](https://doi.org/10.1162/neco.1992.4.3.415). Neural Computation, 4(3), 415-447.
- MacKay, D. J. C. (2003). [Information Theory, Inference and Learning Algorithms](http://www.inference.phy.cam.ac.uk/mackay/itila/). Cambridge University Press.
- Murray, I. (2008). [Introduction to Gaussian processes](https://homepages.inf.ed.ac.uk/imurray2/teaching/08gp_slides.pdf). Lecture slides, University of Toronto.
- Rasmussen, C. E. and Ghahramani, Z. (2001). [Occam's razor](https://proceedings.neurips.cc/paper/2000/hash/0950ca92a4dcf426067cfd2246bb5ff3-Abstract.html). Advances in Neural Information Processing Systems 13, 294-300.
- Rasmussen, C. E. and Williams, C. K. I. (2006). [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/). MIT Press.
- Stein, M. L. (1999). [Interpolation of Spatial Data: Some Theory for Kriging](https://doi.org/10.1007/978-1-4612-1494-6). Springer.
