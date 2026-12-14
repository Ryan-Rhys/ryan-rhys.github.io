---
layout: post
title: An Introduction to Bayesian Optimisation
date: 2026-12-13 12:30:00
description: "An introduction to Bayesian optimisation covering black-box optimisation, surrogate models and acquisition functions, adapted from my PhD thesis."
tags: ["Bayesian Optimisation", "Gaussian Processes"]
categories: Research
thumbnail: assets/img/bo_illustration.png
thumbnail_alt: "Three iterations of Bayesian optimisation showing the surrogate model, the noise-free objective, the acquisition function and the next sampling location"
giscus_comments: true
pseudocode: true
---

> This post is adapted, with minor edits, from Section 2.2 of my PhD thesis, [Gaussian Processes at Extreme Lengthscales: From Molecules to Black Holes](https://www.repository.cam.ac.uk/items/af055887-133e-40b0-a2c5-cf24835a6698) (University of Cambridge, 2023). The figure is reproduced from the thesis. The post assumes the material in the companion post, [An Introduction to Gaussian Processes]({% post_url 2026-12-13-gaussian-processes %}), which is adapted from Section 2.1.

## Bayesian Optimisation

Bayesian optimisation (BO) ([Kushner, 1962](<https://doi.org/10.1016/0022-247X(62)90011-2>); [Kushner, 1964](https://doi.org/10.1115/1.3653121); [Močkus, 1974](https://doi.org/10.1007/3-540-07165-2_55); [Zhilinskas, 1975](https://doi.org/10.1007/BF01069961); Mockus et al., 1978) is a data-efficient methodology for solving black-box optimisation problems.

I gained a lot from reading the PhD theses of [Snoek (2013)](https://hdl.handle.net/1807/43732) and [Gelbart (2015)](https://dash.harvard.edu/handle/1/17467236), and I recommend both theses to readers who are new to BO.

<div class="row justify-content-center mt-3">
    <div class="col-sm-12 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/bo_iterations.gif" class="img-fluid rounded" alt="An animation of three iterations of Bayesian optimisation showing the surrogate model and the acquisition function" %}
    </div>
</div>
<div class="caption">
    Three iterations of BO on a one-dimensional objective. Left: the GP surrogate (blue) and its uncertainty, fitted to the points queried so far (black), with the noise-free objective (dashed). Right: the acquisition function, whose maximiser is the next sampling location (dashed vertical line).
</div>

### Black-Box Optimisation

In many problems in science and engineering we are interested in solving global optimisation problems of the form

$$
\mathbf{x}^{\star} = \arg\max_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x}), \tag{1}
$$

where $$f:\mathcal{X} \rightarrow\mathbb{R}$$ is a function over an input domain $$\mathcal{X}$$ which is typically a compact subset of $$\mathbb{R}^d$$ but may also be non-numeric in the case of molecular representations such as graphs and strings. Equation (1) is also a black-box optimisation problem in the sense that it possesses the following properties:

1. **Black-Box Objective:** We do not have the analytic form of $$f$$ nor do we have access to its gradients. We can, however, evaluate $$f$$ pointwise anywhere in the input domain $$\mathcal{X}$$.
2. **Expensive Evaluations:** Choosing an input $$\mathbf{x}$$ and evaluating $$f(\mathbf{x})$$ takes a very long time or incurs a large financial cost.
3. **Noise:** The evaluation of a given $$\mathbf{x}$$ is a noisy process. In addition, this noise may vary across $$\mathcal{X}$$, making the underlying process heteroscedastic.

A motivating example is molecular property optimisation where the input domain $$\mathcal{X}$$ is a set of molecular graphs $$\{ \mathbf{x} : \mathbf{x} \in \mathcal{X}\}$$ and the black-box function $$f(\mathbf{x})$$ is the property of the molecule to be optimised. The function $$f$$ maps a molecule to its property, but its analytic form is unknown and so instead $$f$$ must be queried through experiment by synthesising a molecule and measuring the value of its property under $$f$$. This is a time-consuming and financially expensive process. In addition, the measurement process using laboratory equipment is typically noisy.

### Solution Methods

In the absence of an analytic form for the function to be optimised, strategies for solving black-box optimisation problems tend to proceed by sequentially evaluating the black-box function until the global optimum is found or the evaluation budget is exhausted. Such strategies may be represented by the abstract blueprint of sequential optimisation outlined in Algorithm 1.

```pseudocode
\begin{algorithm}
\caption{Sequential Optimisation}
\begin{algorithmic}
\INPUT initial dataset $\mathcal{D}$ \COMMENT{may be empty}
\REPEAT
    \STATE $\mathbf{x} \gets \mathrm{Policy}(\mathcal{D})$ \COMMENT{select the next input}
    \STATE $y \gets \mathrm{Evaluate}(\mathbf{x})$ \COMMENT{evaluate the black-box at the chosen input}
    \STATE $\mathcal{D} \gets \mathcal{D} \cup \{(\mathbf{x}, y)\}$ \COMMENT{update the dataset}
\UNTIL{termination condition reached, e.g. evaluation budget exhausted}
\RETURN $\mathcal{D}$
\end{algorithmic}
\end{algorithm}
```

Sequential optimisation algorithms differ in their choice of policy, or in other words, how they make use of the dataset of evaluations $$\mathcal{D}$$. Strategies may be non-adaptive in the sense that they ignore $$\mathcal{D}$$ completely, or they may be adaptive in the sense that they use the information about the black-box function stored within $$\mathcal{D}$$ to inform the selection of the next input $$\mathbf{x}$$ ([Garnett, 2023](https://bayesoptbook.com/)). Some of the most relevant solution methods for black-box optimisation include:

**Grid Search:** Perhaps the most well-known strategy for black-box optimisation problems, such as machine learning hyperparameter tuning, is grid search. Grid search is a deterministic, non-adaptive strategy where the policy consists of an exhaustive search through the input domain $$\mathcal{X}$$ by manually specifying a subset of inputs to query. Typically the manually-specified inputs are evenly spaced throughout the input domain and hence assume the form of a "grid". Grid search suffers from the curse of dimensionality ([Bellman, 1957](https://books.google.com/books/about/Dynamic_Programming.html?id=wdtoPwAACAAJ)) since the number of inputs to evaluate grows exponentially as a function of the dimensionality of $$\mathbf{x}$$. Grid search is still a popular strategy in practice, however, due to its ease of implementation and the fact that it is "embarrassingly parallel" in so far as evaluations tend to be independent of each other.

**Random Search:** This stochastic, non-adaptive strategy consists of draws from a uniform density over the input domain $$\mathcal{X}$$. It has been demonstrated empirically that in high dimensions, random search can often outperform grid search due to its robustness to non-informative dimensions of the input space ([Bergstra and Bengio, 2012](https://www.jmlr.org/papers/v13/bergstra12a.html)). Random search is commonly used as a baseline strategy.

**Bayesian Optimisation:** A third solution method is an adaptive strategy where the policy is derived from Bayesian decision theory ([DeGroot, 1970](https://doi.org/10.1002/0471729000); [Berger, 1985](https://doi.org/10.1007/978-1-4757-4286-2); [Robert, 2007](https://doi.org/10.1007/0-387-71599-1)) and formalises the approach to decision-making under uncertainty with respect to the unknown objective function. BO has recently achieved notable and widely-publicised success as a component of AlphaGo ([Chen et al., 2018](https://arxiv.org/abs/1812.06855)) as well as across applications including chemical reaction optimisation ([Shields et al., 2021](https://doi.org/10.1038/s41586-021-03213-y)), robotics ([Calandra et al., 2016](https://doi.org/10.1007/s10472-015-9463-9)), and machine learning hyperparameter optimisation ([Turner et al., 2021](https://arxiv.org/abs/2104.10201); [Cowen-Rivers et al., 2022](https://doi.org/10.1613/jair.1.13643)). BO will be the focus from hereon in.

<div class="row justify-content-center mt-3">
    <div class="col-sm-10 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/bo_illustration.png" class="img-fluid rounded" zoomable=true alt="Three iterations of Bayesian optimisation showing the surrogate model, the noise-free objective, the acquisition function and the next sampling location" %}
    </div>
</div>
<div class="caption">
    Figure 1: An illustration of the Bayesian optimisation algorithm.
</div>

### The Bayesian Optimisation Algorithm

The BO algorithm, illustrated in Algorithm 2, implements the policy from Algorithm 1 through the use of two components:

```pseudocode
\begin{algorithm}
\caption{Bayesian Optimisation}
\begin{algorithmic}
\INPUT initial dataset $\mathcal{D}$ \COMMENT{may be empty}
\REPEAT
    \STATE choose $\mathbf{x}$ by optimising $\alpha$, the acquisition function
    \STATE $\mathbf{x} \gets \arg\max_{\mathbf{x} \in \mathcal{X}} \alpha(\mathbf{x}; \mathcal{D})$
    \STATE $y \gets \mathrm{Evaluate}(\mathbf{x})$ \COMMENT{evaluate the black-box at the chosen input}
    \STATE $\mathcal{D} \gets \mathcal{D} \cup \{(\mathbf{x}, y)\}$ \COMMENT{update the dataset and surrogate model}
\UNTIL{termination condition reached, e.g. evaluation budget exhausted}
\RETURN $\mathcal{D}$
\end{algorithmic}
\end{algorithm}
```

**Surrogate Model:** A flexible probabilistic model that captures the prior belief about the behaviour of the black-box objective $$f(\mathbf{x})$$. A probabilistic model is necessary to ensure that uncertainty in the values of the black-box objective is maintained across the design space. This uncertainty measure is then used to inform the data collection policy known as the acquisition function. When a new data point is collected, the surrogate model is updated by means of re-training.

**Acquisition Function:** The acquisition function $$\alpha(\mathbf{x}, \mathcal{D})$$ determines the next input on a given iteration of BO by leveraging the uncertainty estimates of the surrogate model to trade off exploration and exploitation. It is beneficial to explore regions of the design space where the value of the objective is unknown, yet with a finite budget of function evaluations it is desirable to exploit the knowledge acquired to locate an input close to the global optimum of the function. From a computational standpoint, the acquisition function should be cheaper to evaluate relative to the black-box function. It should also be easy to optimise ([Wilson et al., 2018](https://arxiv.org/abs/1805.10196); [Grosnit et al., 2021a](https://www.jmlr.org/papers/v22/20-1422.html); [Schweidtmann et al., 2020](https://arxiv.org/abs/2005.10902)).

The pseudocode for BO in Algorithm 2 does not represent a single instantiation of an algorithm but rather a class of algorithms reflecting the broad range of choices available for both the surrogate model and the acquisition function. The set of criteria for choosing the surrogate model and the acquisition function will now be discussed.

### The Surrogate Model

The desiderata for the surrogate model in BO are often related to the quality of the posterior distribution and the scalability of the model. In an idealised scenario, viewing Bayesian inference as an optimal calculus for dealing with incomplete information ([Turner, 2010](https://discovery.ucl.ac.uk/id/eprint/19231/); [Cox, 1961](https://www.press.jhu.edu/books/title/1089/algebra-probable-inference); [Jaynes, 2003](https://doi.org/10.1017/CBO9780511790423); [MacKay, 2003](http://www.inference.phy.cam.ac.uk/mackay/itila/)), one would obtain uncertainty estimates using full Bayesian inference over the surrogate model posterior. Full Bayesian inference is computationally demanding however and can be infeasible if the BO problem features a large dataset or a long horizon of function evaluations. To date, GPs have been the model of choice for BO on small datasets due to the ability to perform full Bayesian inference. GP surrogates have the following strengths and weaknesses from the point of view of BO:

#### Strengths

1. Full Bayesian inference, admits a closed-form posterior predictive distribution via exact inference. In contrast, approximate inference methods run the risk of degrading the quality of the uncertainty estimates ([Foong et al., 2020](https://arxiv.org/abs/1909.00719)). The importance of uncertainty estimate quality in obtaining strong empirical performance is regularly emphasised in the BO literature ([Shahriari et al., 2015](https://doi.org/10.1109/JPROC.2015.2494218); [Garnett, 2023](https://bayesoptbook.com/)).
2. We can perform Bayesian model selection at the hyperparameter level meaning that we are more robust to overfitting. This is facilitated by an analytic form for the marginal likelihood.
3. Few of the GP's hyperparameters need to be determined by hand for example through hyperparameter search routines. This makes GPs well-suited to problems such as BO in which running hyperparameter search per iteration of the BO loop is not practically feasible ([MacKay, 2003](http://www.inference.phy.cam.ac.uk/mackay/itila/)).

#### Weaknesses

1. Common choices of GP kernels are stationary kernels, meaning they cannot accurately model situations in which the complexity of the objective function varies in different regions of the input space. While non-stationary kernels, warping functions ([Cowen-Rivers et al., 2022](https://doi.org/10.1613/jair.1.13643); [Balandat et al., 2020](https://arxiv.org/abs/1910.06403)), deep GPs ([Damianou and Lawrence, 2013](https://arxiv.org/abs/1211.0358); [Hebbal et al., 2021](https://arxiv.org/abs/1905.03350)), and normalising flows ([Maroñas et al., 2021](https://arxiv.org/abs/2011.01596)) are potential solutions, they introduce additional complexity into the BO algorithm.
2. The GP marginal distribution is not heavy-tailed. If outlier detection is a concern for example, one may wish to employ a heavier-tailed distribution such as the student T-process of [Shah et al. (2014)](https://arxiv.org/abs/1402.4306) which has shown some success as a surrogate for BO ([Martinez-Cantin et al., 2017](https://arxiv.org/abs/1707.05729)).
3. The observation model assumes homoscedastic Gaussian noise. While modifications to the standard GP framework exist to capture more complex noise distributions ([Griffiths et al., 2021](https://doi.org/10.1088/2632-2153/ac298c); [Makarova et al., 2021](https://arxiv.org/abs/2111.03637)), they likely require more data in order to operate effectively.
4. The most frequently cited downside of the GP framework for BO is the computational complexity of performing full Bayesian inference. Computing the inverse of the covariance matrix $$[K(\mathbf{X}, \mathbf{X}) + I\sigma^2_y]^{-1}$$ is $$O(N^3)$$ in the number of data points $$N$$. This covariance matrix appears in the expression for the marginal likelihood in addition to the predictive mean and covariance. A mitigating factor is that, for a fixed set of kernel hyperparameters, the Cholesky decomposition of this matrix may be computed once and stored, yielding a complexity of $$O(N^2)$$ for future predictions. In BO, however, the kernel hyperparameters are recomputed each time a new data point is collected. The $$O(N^3)$$ complexity cannot be avoided in this instance. Scalable surrogate model alternatives such as deep neural networks (DNNs) ([Snoek et al., 2015](https://proceedings.mlr.press/v37/snoek15.html); [Springenberg et al., 2016](https://proceedings.neurips.cc/paper/2016/hash/a96d3afec184766bfeca7a9f989fc7e7-Abstract.html); [Perrone et al., 2018](https://proceedings.neurips.cc/paper/2018/hash/14c879f3f5d8ed93a09f6090d77c2cc3-Abstract.html); [White et al., 2021](https://arxiv.org/abs/1910.11858)), sparse GPs ([Gómez-Bombarelli et al., 2018](https://doi.org/10.1021/acscentsci.7b00572); [Griffiths and Hernández-Lobato, 2020](https://doi.org/10.1039/C9SC04026A)), and transformers ([Maraval et al., 2022](https://arxiv.org/abs/2205.13902)) have been trialled but face challenges in terms of the quality of the model uncertainty estimates.
5. GPs often struggle to model functions in high-dimensional, continuous input spaces. In as little as $$10$$ input dimensions, the predictive capabilities of GPs can be impaired because the covariance function stipulates that inputs separated by more than a few lengthscales are negligibly correlated ([Garnett et al., 2014](https://arxiv.org/abs/1310.6740)). As such, the majority of the input domain $$\mathcal{X}$$ may be uncorrelated with the observed data making prediction challenging. Some popular approaches in high-dimensional spaces include embedding methods such as variational autoencoders (VAEs) which seek to learn a low-dimensional embedding of the input data ([Gómez-Bombarelli et al., 2018](https://doi.org/10.1021/acscentsci.7b00572); [Griffiths and Hernández-Lobato, 2020](https://doi.org/10.1039/C9SC04026A); [Grosnit et al., 2021b](https://arxiv.org/abs/2106.03609); [Verma and Chakraborty, 2021](https://neurips.cc/virtual/2021/48596); [Hie and Yang, 2022](https://doi.org/10.1016/j.sbi.2021.11.002); [Maus et al., 2022](https://arxiv.org/abs/2201.11872)).

In the BO problems considered in my thesis, however, many of the aforementioned limitations of GPs do not apply. The scientific datasets lie in the small data regime due to factors such as the expense of collecting laboratory measurements of synthesised molecules or the limited observational history of celestial objects and so the scalability of the surrogate model is not an issue. Similarly, the only high-dimensional input space considered is that of molecular fingerprints in which each input dimension is binary and so the problem of extrapolation in high-dimensional, continuous input spaces is avoided. The only exception is the case of the attempt to model heteroscedastic noise distributions. In this case a bespoke heteroscedastic GP surrogate and acquisition function is devised.

### The Acquisition Function

A sequential optimisation algorithm such as that defined in Algorithm 1 requires a policy or acquisition function $$\alpha:\mathcal{X} \to \mathbb{R}$$ to provide a score for each potential observation.

#### Evaluation of Policies

The ideal performance metric for a BO scheme would quantify how close the set of queried inputs were to the global optimum of the black-box function. Regret is one such metric for quantifying optimisation performance that is commonly used in the analysis of optimisation algorithms. While there are many formulations of regret in different contexts, the central idea is to compare the values of the objective function visited during optimisation with the value of the global optimum. The larger the gap between these values is, the more regret is retrospectively incurred. The instantaneous regret is defined as $$r_n(\mathbf{x}) = f^* - f(\mathbf{x}_n)$$, where $$f^*$$ is the global optimum of the black-box and $$f(\mathbf{x}_n)$$ is the value of the function queried at the input $$\mathbf{x}_n$$ at iteration $$n$$. Two derived forms of regret are typically used in theoretical analysis of optimisation algorithm performance:

1. **Simple Regret:** gives the instantaneous regret at the final iteration of BO as $$r_\tau = f^* - \max f(\mathbf{x}_\tau)$$, where $$\mathbf{x}_\tau$$ represent the set of inputs queried at the terminal iteration $$\tau$$. This metric has the advantage of not punishing the algorithm for explorative queries early in the search procedure.
2. **Cumulative Regret:** is defined as $$R_N = \frac{1}{N} \sum_{n=0}^N r_n$$, where $$r_n$$ is the instantaneous regret at iteration $$n$$. Thus the cumulative regret is an average over all queries. The simple regret can be obtained by taking the last term, $$r_N$$, in the expression for the cumulative regret as the performance metric and setting $$N = \tau$$, where $$\tau$$ is the terminal iteration.

#### Designing an Optimal Policy

In terms of designing an optimal policy, however, the regret metric cannot be used directly since the global optimum $$f^*$$ is unknown. In this instance a concept from Bayesian decision theory known as the utility $$u(a, \psi, \mathcal{D})$$ can be applied, where $$a$$ represents the action i.e. a choice of query location $$\mathbf{x}$$, $$\psi$$ represents the uncertain elements in the optimisation problem e.g. the objective function values, and $$\mathcal{D}$$ is the dataset of input/observation pairs collected so far. Maximising the expected utility of the data returned by the optimisation algorithm at a given iteration, however, requires consideration of the entire remainder of the optimisation query budget. Under such long time horizons the optimal policy becomes prohibitive to compute. Some attempts have been made to approximate an idealised look-ahead policy ([Garnett et al., 2010](https://doi.org/10.1145/1791212.1791238); [Ginsbourger et al., 2010](https://doi.org/10.1007/978-3-642-10701-6_6); [González et al., 2016](https://arxiv.org/abs/1510.06299)) but in practice most BO policies take the form of acquisition functions; myopic heuristics that attempt to trade off exploration and exploitation. When linked with the probabilistic surrogate model, this translates to greedily selecting queries which have high (for maximisation problems) predictive mean (exploitation) and high predictive variance (exploration).

#### Classes of Acquisition Functions

While there exist a broad range of acquisition functions ([Shahriari et al., 2015](https://doi.org/10.1109/JPROC.2015.2494218); [Grosnit et al., 2021a](https://www.jmlr.org/papers/v22/20-1422.html)), a large subset of commonly-used acquisitions can be divided into three classes:

1. **Optimistic Acquisition Functions:** An example of this type of acquisition function is the Upper Confidence Bound (UCB) ([Srinivas et al., 2010](https://arxiv.org/abs/0912.3995)). In the bandits literature these methods are described by the term "optimism in the face of uncertainty" because they assign higher values to actions with high uncertainty.
2. **Improvement-Based Acquisition Functions:** Are defined relative to some incumbent target, typically taken to be the best queried value found so far in the optimisation. Examples of this class include Probability of Improvement (PI) ([Kushner, 1964](https://doi.org/10.1115/1.3653121)) and Expected Improvement (EI) (Šaltenis, 1971; Mockus et al., 1978; [Jones et al., 1998](https://doi.org/10.1023/A:1008306431147)).
3. **Information-Based Acquisition Functions:** In these methods, the posterior over the unknown optimiser $$\mathbf{x}_*$$, induced implicitly by the posterior distribution over objective functions, is used as a means of selecting queries. Instances of this class of acquisition function include Thompson Sampling (TS) ([Thompson, 1933](https://doi.org/10.1093/biomet/25.3-4.285)), Entropy Search (ES) ([Hennig and Schuler, 2012](https://www.jmlr.org/papers/v13/hennig12a.html)), Predictive Entropy Search (PES) ([Hernández-Lobato et al., 2014](https://arxiv.org/abs/1406.2541)), General-Purpose Information-Based Bayesian Optimisation (GIBBON) ([Moss et al., 2021](https://www.jmlr.org/papers/v22/21-0120.html)), and the Informational Approach to Global Optimization (IAGO) ([Villemonteix et al., 2009](https://doi.org/10.1007/s10898-008-9354-2)).

Additionally, ensembles of acquisition functions known as portfolios are popular in practice and may perform better than any individual acquisition function ([Hoffman et al., 2011](https://arxiv.org/abs/1009.5419); [Hoffman, 2013](https://open.library.ubc.ca/collections/24/items/1.0052214); [Shahriari et al., 2014](https://arxiv.org/abs/1406.4625); [Cowen-Rivers et al., 2022](https://doi.org/10.1613/jair.1.13643)).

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

- Balandat, M., Karrer, B., Jiang, D., Daulton, S., Letham, B., Wilson, A. G. and Bakshy, E. (2020). [BoTorch: A framework for efficient Monte-Carlo Bayesian optimization](https://arxiv.org/abs/1910.06403). Advances in Neural Information Processing Systems, 33, 21524-21538.
- Bellman, R. (1957). [Dynamic Programming](https://books.google.com/books/about/Dynamic_Programming.html?id=wdtoPwAACAAJ). Princeton University Press.
- Berger, J. O. (1985). [Statistical Decision Theory and Bayesian Analysis](https://doi.org/10.1007/978-1-4757-4286-2). Springer.
- Bergstra, J. and Bengio, Y. (2012). [Random search for hyper-parameter optimization](https://www.jmlr.org/papers/v13/bergstra12a.html). Journal of Machine Learning Research, 13, 281-305.
- Calandra, R., Seyfarth, A., Peters, J. and Deisenroth, M. P. (2016). [Bayesian optimization for learning gaits under uncertainty](https://doi.org/10.1007/s10472-015-9463-9). Annals of Mathematics and Artificial Intelligence, 76(1-2), 5-23.
- Chen, Y., Huang, A., Wang, Z., Antonoglou, I., Schrittwieser, J., Silver, D. and de Freitas, N. (2018). [Bayesian optimization in AlphaGo](https://arxiv.org/abs/1812.06855). arXiv:1812.06855.
- Cowen-Rivers, A. I., Lyu, W., Tutunov, R., Wang, Z., Grosnit, A., Griffiths, R.-R., Maraval, A. M., Jianye, H., Wang, J., Peters, J. and Bou-Ammar, H. (2022). [HEBO: Pushing the limits of sample-efficient hyper-parameter optimisation](https://doi.org/10.1613/jair.1.13643). Journal of Artificial Intelligence Research, 74, 1269-1349.
- Cox, R. T. (1961). [The Algebra of Probable Inference](https://www.press.jhu.edu/books/title/1089/algebra-probable-inference). Johns Hopkins Press.
- Damianou, A. and Lawrence, N. D. (2013). [Deep Gaussian processes](https://arxiv.org/abs/1211.0358). Artificial Intelligence and Statistics, 207-215.
- DeGroot, M. H. (1970). [Optimal Statistical Decisions](https://doi.org/10.1002/0471729000). John Wiley & Sons.
- Foong, A., Burt, D., Li, Y. and Turner, R. (2020). [On the expressiveness of approximate inference in Bayesian neural networks](https://arxiv.org/abs/1909.00719). Advances in Neural Information Processing Systems, 33, 15897-15908.
- Garnett, R. (2023). [Bayesian Optimization](https://bayesoptbook.com/). Cambridge University Press.
- Garnett, R., Osborne, M. A. and Hennig, P. (2014). [Active learning of linear embeddings for Gaussian processes](https://arxiv.org/abs/1310.6740). Proceedings of the Thirtieth Conference on Uncertainty in Artificial Intelligence, 230-239.
- Garnett, R., Osborne, M. A. and Roberts, S. J. (2010). [Bayesian optimization for sensor set selection](https://doi.org/10.1145/1791212.1791238). Proceedings of the 9th ACM/IEEE International Conference on Information Processing in Sensor Networks, 209-219.
- Gelbart, M. A. (2015). [Constrained Bayesian Optimization and Applications](https://dash.harvard.edu/handle/1/17467236). PhD thesis, Harvard University.
- Ginsbourger, D., Le Riche, R. and Carraro, L. (2010). [Kriging is well-suited to parallelize optimization](https://doi.org/10.1007/978-3-642-10701-6_6). Computational Intelligence in Expensive Optimization Problems, 131-162. Springer.
- Gómez-Bombarelli, R., Wei, J. N., Duvenaud, D., Hernández-Lobato, J. M., Sánchez-Lengeling, B., Sheberla, D., Aguilera-Iparraguirre, J., Hirzel, T. D., Adams, R. P. and Aspuru-Guzik, A. (2018). [Automatic chemical design using a data-driven continuous representation of molecules](https://doi.org/10.1021/acscentsci.7b00572). ACS Central Science, 4(2), 268-276.
- González, J., Osborne, M. and Lawrence, N. (2016). [GLASSES: Relieving the myopia of Bayesian optimisation](https://arxiv.org/abs/1510.06299). Artificial Intelligence and Statistics, 790-799.
- Griffiths, R.-R. and Hernández-Lobato, J. M. (2020). [Constrained Bayesian optimization for automatic chemical design using variational autoencoders](https://doi.org/10.1039/C9SC04026A). Chemical Science, 11(2), 577-586.
- Griffiths, R.-R., Aldrick, A. A., Garcia-Ortegon, M., Lalchand, V. and Lee, A. A. (2021). [Achieving robustness to aleatoric uncertainty with heteroscedastic Bayesian optimisation](https://doi.org/10.1088/2632-2153/ac298c). Machine Learning: Science and Technology, 3(1), 015004.
- Grosnit, A., Cowen-Rivers, A. I., Tutunov, R., Griffiths, R.-R., Wang, J. and Bou-Ammar, H. (2021a). [Are we forgetting about compositional optimisers in Bayesian optimisation?](https://www.jmlr.org/papers/v22/20-1422.html) Journal of Machine Learning Research, 22(160), 1-78.
- Grosnit, A., Tutunov, R., Maraval, A. M., Griffiths, R.-R., Cowen-Rivers, A. I., Yang, L., Zhu, L., Lyu, W., Chen, Z., Wang, J., Peters, J. and Bou-Ammar, H. (2021b). [High-dimensional Bayesian optimisation with variational autoencoders and deep metric learning](https://arxiv.org/abs/2106.03609). arXiv:2106.03609.
- Hebbal, A., Brevault, L., Balesdent, M., Talbi, E.-G. and Melab, N. (2021). [Bayesian optimization using deep Gaussian processes with applications to aerospace system design](https://arxiv.org/abs/1905.03350). Optimization and Engineering, 22(1), 321-361.
- Hennig, P. and Schuler, C. J. (2012). [Entropy search for information-efficient global optimization](https://www.jmlr.org/papers/v13/hennig12a.html). Journal of Machine Learning Research, 13, 1809-1837.
- Hernández-Lobato, J. M., Hoffman, M. W. and Ghahramani, Z. (2014). [Predictive entropy search for efficient global optimization of black-box functions](https://arxiv.org/abs/1406.2541). Advances in Neural Information Processing Systems, 918-926.
- Hie, B. L. and Yang, K. K. (2022). [Adaptive machine learning for protein engineering](https://doi.org/10.1016/j.sbi.2021.11.002). Current Opinion in Structural Biology, 72, 145-152.
- Hoffman, M. W. (2013). [Decision Making with Inference and Learning Methods](https://open.library.ubc.ca/collections/24/items/1.0052214). PhD thesis, University of British Columbia.
- Hoffman, M., Brochu, E. and de Freitas, N. (2011). [Portfolio allocation for Bayesian optimization](https://arxiv.org/abs/1009.5419). Proceedings of the Twenty-Seventh Conference on Uncertainty in Artificial Intelligence, 327-336.
- Jaynes, E. T. (2003). [Probability Theory: The Logic of Science](https://doi.org/10.1017/CBO9780511790423). Cambridge University Press.
- Jones, D. R., Schonlau, M. and Welch, W. J. (1998). [Efficient global optimization of expensive black-box functions](https://doi.org/10.1023/A:1008306431147). Journal of Global Optimization, 13(4), 455-492.
- Kushner, H. J. (1962). [A versatile stochastic model of a function of unknown and time varying form](<https://doi.org/10.1016/0022-247X(62)90011-2>). Journal of Mathematical Analysis and Applications, 5(1), 150-167.
- Kushner, H. J. (1964). [A new method of locating the maximum point of an arbitrary multipeak curve in the presence of noise](https://doi.org/10.1115/1.3653121). Journal of Basic Engineering, 86(1), 97-106.
- MacKay, D. J. C. (2003). [Information Theory, Inference and Learning Algorithms](http://www.inference.phy.cam.ac.uk/mackay/itila/). Cambridge University Press.
- Makarova, A., Usmanova, I., Bogunovic, I. and Krause, A. (2021). [Risk-averse heteroscedastic Bayesian optimization](https://arxiv.org/abs/2111.03637). Advances in Neural Information Processing Systems, 34, 17235-17245.
- Maraval, A., Zimmer, M., Grosnit, A., Tutunov, R., Wang, J. and Bou-Ammar, H. (2022). [Sample-efficient optimisation with probabilistic transformer surrogates](https://arxiv.org/abs/2205.13902). arXiv:2205.13902.
- Maroñas, J., Hamelijnck, O., Knoblauch, J. and Damoulas, T. (2021). [Transforming Gaussian processes with normalizing flows](https://arxiv.org/abs/2011.01596). International Conference on Artificial Intelligence and Statistics, 1081-1089.
- Martinez-Cantin, R., McCourt, M. and Tee, K. (2017). [Robust Bayesian optimization with Student-t likelihood](https://arxiv.org/abs/1707.05729). arXiv:1707.05729.
- Maus, N., Jones, H. T., Moore, J. S., Kusner, M. J., Bradshaw, J. and Gardner, J. R. (2022). [Local latent space Bayesian optimization over structured inputs](https://arxiv.org/abs/2201.11872). arXiv:2201.11872.
- Močkus, J. (1974). [On Bayesian methods for seeking the extremum](https://doi.org/10.1007/3-540-07165-2_55). Optimization Techniques IFIP Technical Conference.
- Mockus, J., Tiesis, V. and Žilinskas, A. (1978). The application of Bayesian methods for seeking the extremum. In Dixon, L. C. W. and Szegö, G. P. (eds), Towards Global Optimization. Elsevier, Amsterdam.
- Moss, H. B., Leslie, D. S., Gonzalez, J. and Rayson, P. (2021). [GIBBON: General-purpose information-based Bayesian optimisation](https://www.jmlr.org/papers/v22/21-0120.html). Journal of Machine Learning Research, 22, 1-49.
- Perrone, V., Jenatton, R., Seeger, M. and Archambeau, C. (2018). [Scalable hyperparameter transfer learning](https://proceedings.neurips.cc/paper/2018/hash/14c879f3f5d8ed93a09f6090d77c2cc3-Abstract.html). Advances in Neural Information Processing Systems, 6846-6856.
- Robert, C. (2007). [The Bayesian Choice: From Decision-Theoretic Foundations to Computational Implementation](https://doi.org/10.1007/0-387-71599-1). Springer.
- Šaltenis, V. R. (1971). One method of multiextremum optimization. Avtomatika i Vychislitel'naya Tekhnika (Automatic Control and Computer Sciences), 5(3), 33-38.
- Schweidtmann, A. M., Bongartz, D., Grothe, D., Kerkenhoff, T., Lin, X., Najman, J. and Mitsos, A. (2020). [Global optimization of Gaussian processes](https://arxiv.org/abs/2005.10902). arXiv:2005.10902.
- Shah, A., Wilson, A. and Ghahramani, Z. (2014). [Student-t processes as alternatives to Gaussian processes](https://arxiv.org/abs/1402.4306). Artificial Intelligence and Statistics, 877-885.
- Shahriari, B., Swersky, K., Wang, Z., Adams, R. P. and de Freitas, N. (2015). [Taking the human out of the loop: A review of Bayesian optimization](https://doi.org/10.1109/JPROC.2015.2494218). Proceedings of the IEEE, 104(1), 148-175.
- Shahriari, B., Wang, Z., Hoffman, M. W., Bouchard-Côté, A. and de Freitas, N. (2014). [An entropy search portfolio for Bayesian optimization](https://arxiv.org/abs/1406.4625). arXiv:1406.4625.
- Shields, B. J., Stevens, J., Li, J., Parasram, M., Damani, F., Alvarado, J. I. M., Janey, J. M., Adams, R. P. and Doyle, A. G. (2021). [Bayesian reaction optimization as a tool for chemical synthesis](https://doi.org/10.1038/s41586-021-03213-y). Nature, 590(7844), 89-96.
- Snoek, J. (2013). [Bayesian Optimization and Semiparametric Models with Applications to Assistive Technology](https://hdl.handle.net/1807/43732). PhD thesis, University of Toronto.
- Snoek, J., Rippel, O., Swersky, K., Kiros, R., Satish, N., Sundaram, N., Patwary, M., Prabhat and Adams, R. (2015). [Scalable Bayesian optimization using deep neural networks](https://proceedings.mlr.press/v37/snoek15.html). International Conference on Machine Learning, 2171-2180.
- Springenberg, J. T., Klein, A., Falkner, S. and Hutter, F. (2016). [Bayesian optimization with robust Bayesian neural networks](https://proceedings.neurips.cc/paper/2016/hash/a96d3afec184766bfeca7a9f989fc7e7-Abstract.html). Advances in Neural Information Processing Systems, 4134-4142.
- Srinivas, N., Krause, A., Kakade, S. and Seeger, M. (2010). [Gaussian process optimization in the bandit setting: No regret and experimental design](https://arxiv.org/abs/0912.3995). Proceedings of the 27th International Conference on Machine Learning, 1015-1022.
- Thompson, W. R. (1933). [On the likelihood that one unknown probability exceeds another in view of the evidence of two samples](https://doi.org/10.1093/biomet/25.3-4.285). Biometrika, 25(3/4), 285-294.
- Turner, R. E. (2010). [Statistical Models for Natural Sounds](https://discovery.ucl.ac.uk/id/eprint/19231/). PhD thesis, University College London.
- Turner, R., Eriksson, D., McCourt, M., Kiili, J., Laaksonen, E., Xu, Z. and Guyon, I. (2021). [Bayesian optimization is superior to random search for machine learning hyperparameter tuning: Analysis of the black-box optimization challenge 2020](https://arxiv.org/abs/2104.10201). NeurIPS 2020 Competition and Demonstration Track.
- Verma, E. and Chakraborty, S. (2021). [Uncertainty-aware labelled augmentations for high dimensional latent space Bayesian optimization](https://neurips.cc/virtual/2021/48596). NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications.
- Villemonteix, J., Vazquez, E. and Walter, E. (2009). [An informational approach to the global optimization of expensive-to-evaluate functions](https://doi.org/10.1007/s10898-008-9354-2). Journal of Global Optimization, 44(4), 509-534.
- White, C., Neiswanger, W. and Savani, Y. (2021). [BANANAS: Bayesian optimization with neural architectures for neural architecture search](https://arxiv.org/abs/1910.11858). Proceedings of the AAAI Conference on Artificial Intelligence, 35, 10293-10301.
- Wilson, J., Hutter, F. and Deisenroth, M. (2018). [Maximizing acquisition functions for Bayesian optimization](https://arxiv.org/abs/1805.10196). Advances in Neural Information Processing Systems, 31, 9884-9895.
- Zhilinskas, A. (1975). [Single-step Bayesian search method for an extremum of functions of a single variable](https://doi.org/10.1007/BF01069961). Cybernetics, 11, 160-166.
