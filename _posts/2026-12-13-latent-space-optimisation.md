---
layout: post
title: "A Decade of Latent Space Optimisation"
date: 2026-12-13 13:00:00
description: "A reflection on ten years of latent space optimisation, from variational autoencoders and automatic chemical design to LLM embeddings trained through a Gaussian process, and on the lineage of the ideas."
tags: ["Bayesian Optimisation", "Gaussian Processes", "Generative Models"]
categories: Research
thumbnail: assets/img/lso_constrained_bo.png
thumbnail_alt: "The latent space of a variational autoencoder for molecules, showing a valid decoded molecule inside the training data region and an invalid one outside it"
giscus_comments: true
---

With the recent publication of [large language models as uncertainty-calibrated optimizers for experimental discovery](https://doi.org/10.1038/s42256-026-01283-z) ([Ranković et al., 2026](https://doi.org/10.1038/s42256-026-01283-z)), I'm writing this post to reflect on ten years of my involvement with latent space optimisation, a field I first became fascinated by as a graduate student at the [University of Cambridge](https://www.cam.ac.uk/). I'm typically reluctant to post on complex technical topics as it's always difficult to choose the granularity of the presentation. With a topic as rich as latent space optimisation there is a near infinite level of detail one can hope to attain to explain the ideas in their clearest and most comprehensive form. While I don't claim to be close to this level of detail, what prompted me to write this post was an effort to highlight and preserve the lineage of ideas in this field.

I have observed a phenomenon in the latent space optimisation literature where the lineage of ideas is broken. One can easily imagine how this might arise. With six-year PhD cycles and PIs becoming interested in other topics, ideas are frequently put aside and shelved only to be reinvented years later by another group employing different terminologies, who go on to recover and sometimes extend the same ideas, sometimes starting with new machinery. I was struck by this phenomenon when reading E. T. Jaynes's book, [Probability Theory: The Logic of Science](https://www.cambridge.org/9780521592710) ([Jaynes, 2003](https://www.cambridge.org/9780521592710)), where he describes Bayesian inference being applied to NMR data in the 1980s ([Bretthorst et al., 1988](https://experts.umn.edu/en/publications/bayesian-analysis-of-time-domain-magnetic-resonance-signals/)). Today, almost 40 years later, it seems as though we are only re-discovering the fact that machine learning, let alone Bayesian machine learning, can be applied to NMR data. Another example of this phenomenon arose during a talk I was giving at the Institute of Astronomy at Cambridge. I was presenting on a Gaussian process modelling approach for the emission data of black-hole accretion discs. During my presentation [Chris Reynolds](https://en.wikipedia.org/wiki/Christopher_S._Reynolds) mentioned papers by [Bill Press](https://en.wikipedia.org/wiki/William_H._Press) from the 90s that had applied something very similar to a Gaussian process to model astrophysical data but without "machine learning" of the hyperparameters through the marginal likelihood ([Rybicki and Press, 1992](https://doi.org/10.1086/171845)). Instead the kernel hyperparameters were fit by hand.

We like to think that technological progress is linear, but if you've observed a research field for a long time you can sometimes be left wondering if we are simply attempting to catch up with our ancestors. Andrew Wiles and [Fermat's Last Theorem](https://www.youtube.com/watch?v=BaKyvr4ar1Q) is perhaps the most romanticised example of this phenomenon.

Through the lens of my own journey, and in the spirit of preserving the history and lineage of ideas, I would like to outline the development of the field of latent space optimisation (Figure 1). Beyond my own journey, at the end of the post I will outline ideas that preceded me, which I discovered during the pandemic while working at Huawei Noah's Ark Lab in London. The post assumes some familiarity with Gaussian processes (GPs) and Bayesian optimisation (BO), which are introduced in two companion tutorials: [An Introduction to Gaussian Processes]({% post_url 2026-12-13-gaussian-processes %}) and [An Introduction to Bayesian Optimisation]({% post_url 2026-12-13-bayesian-optimisation %}).

<div class="row justify-content-center mt-3">
    <div class="col-sm-12 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/lso_timeline.png" class="img-fluid rounded" zoomable=true alt="A timeline of latent space optimisation: VAEs in 2014, automatic chemical design in 2016, weighted retraining in 2020 and GOLLuM in 2026" %}
    </div>
</div>
<div class="caption">
    Figure 1: A timeline of the four developments around which this post is organised.
</div>

## Variational Autoencoders

When I arrived in Cambridge as a machine learning graduate student at the [Computational and Biological Learning Lab](https://cbl.eng.cam.ac.uk/) in 2016 there was great excitement about variational autoencoders (VAEs), one of the first examples of a scalable generative model, formulated independently by [Kingma](https://en.wikipedia.org/wiki/Durk_Kingma) and [Welling](https://en.wikipedia.org/wiki/Max_Welling) ([2014](https://arxiv.org/abs/1312.6114)) and [Rezende et al. (2014)](https://arxiv.org/abs/1401.4082).

A VAE consists of an encoder $$q_{\phi}(\mathbf{z} \mid \mathbf{x})$$, which maps an input $$\mathbf{x}$$ to a distribution over a continuous latent variable $$\mathbf{z}$$, and a decoder $$p_{\theta}(\mathbf{x} \mid \mathbf{z})$$, which maps a latent point back to the input space. The encoder and the decoder are trained jointly by maximising the evidence lower bound,

$$
\mathcal{L}(\theta, \phi; \mathbf{x}) = \mathbb{E}_{q_{\phi}(\mathbf{z} \mid \mathbf{x})}\big[\log p_{\theta}(\mathbf{x} \mid \mathbf{z})\big] - \text{KL}\big(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \,\Vert\, p(\mathbf{z})\big), \tag{1}
$$

where the first term rewards accurate reconstruction of the input and the second term keeps the encoder distribution close to the prior $$p(\mathbf{z})$$. Decoding points sampled from the prior generates new objects.

The key innovations of Kingma and Welling's inception of the VAE are the stochastic gradient variational Bayes (SGVB) estimator and the auto-encoding variational Bayes (AEVB) algorithm. The SGVB estimator makes use of the reparameterisation trick to create an estimator of the lower bound that is low variance, agnostic to conjugacy and amenable to vanilla backpropagation. The AEVB algorithm admits amortised inference via a recognition network, as opposed to maintaining separate variational parameters for each data point, and the recognition network can be trained jointly with the generative network, as opposed to the earlier wake-sleep algorithm ([Hinton et al., 1995](https://doi.org/10.1126/science.7761831)), which did not admit joint training on a single objective.

Practically, the VAE provided a facile way of developing a density model $$p(\mathbf{x})$$ over objects such as images (Figure 2). The excitement came from sampling the learned distribution, which permitted the generation of novel, highly realistic images of people who had never existed in the real world. The VAE was an early forerunner of the field that has now been popularised as generative AI.

<div class="row justify-content-center mt-3">
    <div class="col-sm-8 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/lso_vae_smile_vector.png" class="img-fluid rounded" zoomable=true alt="Six versions of a face image produced by a VAE, ranging from smiling to sad" %}
    </div>
</div>
<div class="caption">
    Figure 2: Image resynthesis with a VAE. An original face image is shifted along a "smile vector" in the latent space, which produces a range of versions of the image from smiling to sad. Figure from <a href="https://arxiv.org/abs/1609.04468">White (2016)</a>, reproduced from <a href="https://arxiv.org/abs/1906.02691">Kingma and Welling (2019)</a>.
</div>

## Automatic Chemical Design

In 2016, researchers had begun to take VAEs and apply them to generate objects beyond images. The next big technical innovation came from automatic chemical design ([Gómez-Bombarelli et al., 2018](https://doi.org/10.1021/acscentsci.7b00572)), where the authors sought not only to generate novel molecules but also to optimise the molecules generated by using Bayesian optimisation (see the [tutorial]({% post_url 2026-12-13-bayesian-optimisation %})). This opened up the possibility that the generative model could be guided to generate objects that maximised a specified objective function (Figure 3).

<div class="row justify-content-center mt-3">
    <div class="col-sm-7 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/lso_vae_chemical_design.png" class="img-fluid rounded" zoomable=true alt="A VAE for chemical design with an encoder, a continuous latent space and a decoder for SMILES strings, and an illustration of optimisation of a property over the latent space" %}
    </div>
</div>
<div class="caption">
    Figure 3: (a) A VAE applied to chemical design. A continuous latent representation of molecules is learned from a large dataset of molecules. An encoder network maps a SMILES string to a point in the latent space and a decoder network maps a latent point back to a SMILES string. (b) The continuous representation allows a gradient-based search for new molecules that score highly on a desired property. Figure from <a href="https://doi.org/10.1021/acscentsci.7b00572">Gómez-Bombarelli et al. (2018)</a>, reproduced from <a href="https://arxiv.org/abs/1906.02691">Kingma and Welling (2019)</a>.
</div>

## Constrained Bayesian Optimisation

The early attempt at automatic chemical design, however, featured the architectural pathology that the BO scheme and the VAE were out of sync. The BO scheme would tell the VAE to generate points that lay far away from its data distribution in order to explore the space. When asked to do so, the VAE would complain that it didn't know how to decode those points because it hadn't seen anything comparable in training (Figure 4). Readers familiar with PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) will see an obvious similarity to clipping.

As a 24-year-old graduate student working with José Miguel Hernández-Lobato, my master's thesis focussed on ameliorating this pathology by applying constrained Bayesian optimisation to restrict the VAE to generate molecules within the support of its learned distribution. By taking baby steps in generation, the VAE would avoid stepping off the cliff of its learned support.

<div class="row justify-content-center mt-3">
    <div class="col-sm-8 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/lso_constrained_bo.png" class="img-fluid rounded" zoomable=true alt="A two-dimensional view of the VAE latent space in which a point inside the training data region decodes to a valid SMILES string and a point outside the region decodes to an invalid SMILES string" %}
    </div>
</div>
<div class="caption">
    Figure 4: The latent space of the VAE, coloured by the value of the objective. The marginal histograms show where the training data lies. A latent point inside the region covered by the training data (green) decodes to a valid SMILES string. A latent point far from the training data (red) decodes to an invalid SMILES string. Figure reproduced from <a href="https://doi.org/10.1039/C9SC04026A">Griffiths and Hernández-Lobato (2020)</a> under a CC BY 3.0 licence.
</div>

The constrained Bayesian optimisation scheme worked well empirically. The work, however, was not well received in the machine learning community. A 2018 ICML reviewer stated:

> "Though I appreciate this is not a nice thing to hear, my honest opinion is that this is not a project that will ever lead to an acceptable paper at a machine learning conference, though a future revision could find a place in an application specific venue or workshop."

While the method was very strong, my presentation of the work was poor. I was a young graduate student, virtually the single author, and working a full-time job as a machine learning engineer. I later submitted the work to Chemical Science in the first year of my PhD at the [Cavendish Laboratory](https://www.phy.cam.ac.uk/) ([Griffiths and Hernández-Lobato, 2020](https://doi.org/10.1039/C9SC04026A)), and today the paper has 671 citations, including one from Yoshua Bengio in a paper on which he is first author ([Bengio et al., 2023](https://arxiv.org/abs/2111.09266)).

The same pathology was also attacked from the side of the generative model. The grammar VAE ([Kusner et al., 2017](https://arxiv.org/abs/1703.01925)), the syntax-directed VAE ([Dai et al., 2018](https://arxiv.org/abs/1802.08786)) and the junction tree VAE ([Jin et al., 2018](https://arxiv.org/abs/1802.04364)) each changed the decoder so that it was more likely to produce valid molecules.

## Weighted Retraining

A major development in the field occurred in 2020, when Austin Tripp and Erik Daxberger published a NeurIPS paper ([Tripp et al., 2020](https://arxiv.org/abs/2006.09191)) that sought to retrain the VAE on the high-scoring data points it had generated (Figure 5). This was a very early attempt at what is now known as recursive self-improvement. In theory, if the VAE was retrained, it could enter into an endless loop in which it kept generating better and better objects. The only ingredient needed to specify the loop would be an appropriate objective function. Conceptually the method was very powerful. Practically, however, one would still need to specify an appropriate objective function, control the joint training of the VAE and the Gaussian process surrogate, and ensure that the optimisation process didn't get stuck in a loop or that the generative model wouldn't catastrophically forget what it had already learned.

<div class="row justify-content-center mt-3">
    <div class="col-sm-10 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/lso_weighted_retraining.png" class="img-fluid rounded" zoomable=true alt="A schematic of latent space optimisation at the starting point, with a fixed generative model, and with weighted retraining of the generative model" %}
    </div>
</div>
<div class="caption">
    Figure 5: Latent space optimisation (LSO) with and without weighted retraining. (a) The generative model before any optimisation. (b) Standard LSO with a fixed generative model, where the optimiser finds only points close to the training data. (c) LSO with weighted retraining, shown midway through and at the end of optimisation. The generative model is retrained on the queried points, weighted by objective value, so the latent space moves towards promising regions and extends beyond the initial data. Top row: a cartoon of the input space and the latent space of the generative model. Bottom row: the latent manifold from the 2D shape area maximisation task. Figure reproduced from <a href="https://arxiv.org/abs/2006.09191">Tripp et al. (2020)</a>.
</div>

## Deep Metric Learning

Around the time of Austin and Erik's publication, I drifted away from generative models as a PhD student at the Cavendish, as my interests were drawn to many disparate and interesting topics, leading to the rather broad and sensationalist title of my [PhD thesis](https://www.repository.cam.ac.uk/handle/1810/346223). In hindsight, however, none of the topics I explored had the same richness and depth as latent space optimisation and it was only in 2021 that I had the opportunity to return to the field as a research scientist at Huawei Noah's Ark Lab in London.

[Haitham Bou-Ammar](https://scholar.google.com/citations?user=AE5suDoAAAAJ), the director at Noah's Ark, had noted a further pathology with the latent space optimisation machinery, in so far as data points were being encoded into the VAE latent space with no knowledge of the label value. As such, data points close in latent space had no guarantee of having similar labels. Gaussian processes assume smooth functions, and hence this lack of a guarantee thwarted attempts to fit the surrogate model. Haitham realised this and proposed a metric learning approach ([Xing et al., 2002](https://papers.nips.cc/paper_files/paper/2002/hash/c3e4035af2a1cde9f21e1ae1951ac80b-Abstract.html); [Weinberger and Saul, 2009](https://www.jmlr.org/papers/v10/weinberger09a.html)) that leverages weak supervision to structure the latent space (Figure 6). Working together, our diagnostic experiments in the resulting paper ([Grosnit et al., 2021](https://arxiv.org/abs/2106.03609)) demonstrated the pathology empirically, and the metric learning fix yielded improved performance.

<div class="row justify-content-center mt-3">
    <div class="col-sm-8 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/lso_deep_metric_learning.png" class="img-fluid rounded" zoomable=true alt="Magnets illustrating latent codes with good function values attracting each other, latent codes with bad function values attracting each other, and the two groups repelling" %}
    </div>
</div>
<div class="caption">
    Figure 6: The magnet analogy for deep metric learning in the latent space of a VAE. Inputs are encoded as distributions over latent codes. The metric loss acts on the function values: latent codes of inputs with good function values are pulled towards each other, latent codes of inputs with bad function values are pulled towards each other, and the two groups are pushed apart. This form of weak supervision facilitates a better GP fit. Figure reproduced from <a href="https://arxiv.org/abs/2106.03609">Grosnit et al. (2021)</a>.
</div>

Other groups pursued related questions over the same period, including the use of decoder uncertainty ([Notin et al., 2021](https://arxiv.org/abs/2107.00096)), local BO in the latent space ([Maus et al., 2022](https://arxiv.org/abs/2201.11872)) and denoising autoencoders for biological sequence design ([Stanton et al., 2022](https://arxiv.org/abs/2203.12742)).

## Large Language Model Embeddings

From 2022-2024, I partially left latent space optimisation again, working on other problems as a research scientist at Meta Research, but was thrilled to return to the area when Bojana Ranković and Philippe Schwaller invited me to join them in a project in late 2024. In that work we replace the VAE latent space with more expressive LLM embeddings. Additionally, Bojana managed to make operational the joint training of both LLM embeddings and the Gaussian process through the marginal likelihood by applying separate learning rates to the LLM parameters and the Gaussian process hyperparameters ([Ranković et al., 2026](https://doi.org/10.1038/s42256-026-01283-z)). The effect of the joint training on the embedding space is illustrated in Figure 7. Earlier work had used LLM embeddings as fixed features for BO ([Ranković and Schwaller, 2023](https://neurips.cc/virtual/2023/78776); [Kristiadi et al., 2024](https://arxiv.org/abs/2402.05015)).

<div class="row justify-content-center mt-3">
    <div class="col-sm-5 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/lso_gollum_smoothing.png" class="img-fluid rounded" zoomable=true alt="A rough objective surface over the pretrained embedding space, labelled hard to optimise, and a smooth objective surface over the trained embedding space, labelled easier to optimise" %}
    </div>
</div>
<div class="caption">
    Figure 7: The effect of training the LLM embeddings through the GP marginal likelihood. Top: in the embedding space of the pretrained LLM, inputs with high and low objective values (orange and purple) are interleaved and the objective is a rough function of the embedding, which is hard to optimise. Bottom: after training, inputs with similar objective values are grouped together and the objective varies smoothly over the embedding space, which is easier to optimise. Figure reproduced from <a href="https://doi.org/10.1038/s42256-026-01283-z">Ranković et al. (2026)</a>.
</div>

This work is important because it opens the door to arbitrarily powerful representations of objects such as molecules, chemical reactions, and proteins. Embedding models have the capacity to subsume all of the information ever written about a molecule and leverage that as a featurisation. Despite having a powerful representation $$\mathbf{x}$$, in the sciences we are still plagued by the sparsity of labels $$y$$. Labels in the sciences, such as reaction yields, are scarce and expensive to acquire through laboratory experiments. As such, low-data regimes are the norm rather than the exception in the experimental sciences and Bayesian optimisation is still the component that optimally leverages scarce $$y$$. The dearth of big data in the sciences was the reason my PhD focussed on Gaussian processes as a tool to operate efficiently in small data regimes.

## Outlook

As a field, latent space optimisation is as exciting as it was in 2016, and the industry adoption of this approach to practical problems ([Sin et al., 2026](https://arxiv.org/abs/2609.11790)) has begun. More recent approaches are starting to experiment with LLM agents as orchestrators of BO machinery ([Agostini et al., 2026](https://doi.org/10.26434/chemrxiv.15011971/v1)), functioning as the human-in-the-loop that BO never had. The generative model itself is also changing. [Lee et al. (2025)](https://arxiv.org/abs/2504.14889) replace the VAE with a normalising flow, whose one-to-one mapping between the input space and the latent space removes the reconstruction gap of the VAE. [Willis et al. (2025)](https://arxiv.org/abs/2509.23800) extend latent space optimisation to diffusion and flow matching models, which lack the low-dimensional latent space of a VAE. A dissenting view on the direction of the field comes from [Moss et al. (2025)](https://proceedings.mlr.press/v267/moss25a.html), who argue for decoupling the generative model from the GP surrogate and fitting the GP in structure space. My thesis is that small data problems will not go away anytime soon and to that end the marriage between LLMs, as orchestrators or as universal representations, and BO, as an optimal calculus for making decisions in low-data regimes, will remain a powerful recipe for the experimental sciences.

## A Final Note on Lineage

With a lot of time on my hands at Huawei Noah's Ark Lab in the midst of the COVID pandemic, I engaged in the exercise of tracing back the ideas of latent space optimisation prior to the invention of VAEs in 2014. I found that people had already considered ideas such as jointly learning an embedding with a predictor ([Urtasun and Darrell, 2007](https://doi.org/10.1145/1273496.1273613); [Snoek et al., 2012](https://www.jmlr.org/papers/v13/snoek12a.html); [Snoek, 2013](https://hdl.handle.net/1807/43732); [Garnett et al., 2014](https://arxiv.org/abs/1310.6740)). The goal there was to create a discriminative latent space, one that was useful for some downstream prediction task. Training a neural network feature extractor through the GP marginal likelihood, which is the mechanism in our LLM work, also has a long history ([Hinton and Salakhutdinov, 2007](https://papers.nips.cc/paper/2007/hash/4b6538a44a1dfdc2b83477cd76dee98e-Abstract.html); [Calandra et al., 2016](https://arxiv.org/abs/1402.5876); [Wilson et al., 2016](https://arxiv.org/abs/1511.02222)). These ideas were likely considered in even earlier work on Gaussian process latent variable models (GPLVMs) ([Lawrence, 2003](https://papers.nips.cc/paper_files/paper/2003/hash/9657c1fffd38824e5ab0472e022e577e-Abstract.html)), although I didn't get far enough to explore the connections with GPLVMs in depth.

If anyone is interested in working on this topic further, please get in touch. I would love to hear from you.

## References

- Agostini, Segura et al. (2026). [Hypothesis-driven multi-objective optimization of the Belousov-Zhabotinsky reaction](https://doi.org/10.26434/chemrxiv.15011971/v1). ChemRxiv.
- Bengio, Y., Lahlou, S., Deleu, T., Hu, E. J., Tiwari, M. and Bengio, E. (2023). [GFlowNet foundations](https://arxiv.org/abs/2111.09266). Journal of Machine Learning Research, 24(210), 1-55.
- Bretthorst, G. L., Hung, C.-C., d'Avignon, D. A. and Ackerman, J. J. H. (1988). [Bayesian analysis of time-domain magnetic resonance signals](https://experts.umn.edu/en/publications/bayesian-analysis-of-time-domain-magnetic-resonance-signals/). Journal of Magnetic Resonance, 79(2), 369-376.
- Calandra, R., Peters, J., Rasmussen, C. E. and Deisenroth, M. P. (2016). [Manifold Gaussian processes for regression](https://arxiv.org/abs/1402.5876). International Joint Conference on Neural Networks.
- Dai, H., Tian, Y., Dai, B., Skiena, S. and Song, L. (2018). [Syntax-directed variational autoencoder for structured data](https://arxiv.org/abs/1802.08786). International Conference on Learning Representations.
- Garnett, R., Osborne, M. A. and Hennig, P. (2014). [Active learning of linear embeddings for Gaussian processes](https://arxiv.org/abs/1310.6740). Proceedings of the Thirtieth Conference on Uncertainty in Artificial Intelligence, 230-239.
- Gómez-Bombarelli, R., Wei, J. N., Duvenaud, D., Hernández-Lobato, J. M., Sánchez-Lengeling, B., Sheberla, D., Aguilera-Iparraguirre, J., Hirzel, T. D., Adams, R. P. and Aspuru-Guzik, A. (2018). [Automatic chemical design using a data-driven continuous representation of molecules](https://doi.org/10.1021/acscentsci.7b00572). ACS Central Science, 4(2), 268-276.
- Griffiths, R.-R. and Hernández-Lobato, J. M. (2020). [Constrained Bayesian optimization for automatic chemical design using variational autoencoders](https://doi.org/10.1039/C9SC04026A). Chemical Science, 11(2), 577-586.
- Grosnit, A., Tutunov, R., Maraval, A. M., Griffiths, R.-R., Cowen-Rivers, A. I., Yang, L., Zhu, L., Lyu, W., Chen, Z., Wang, J., Peters, J. and Bou-Ammar, H. (2021). [High-dimensional Bayesian optimisation with variational autoencoders and deep metric learning](https://arxiv.org/abs/2106.03609). arXiv:2106.03609.
- Hinton, G. E. and Salakhutdinov, R. (2007). [Using deep belief nets to learn covariance kernels for Gaussian processes](https://papers.nips.cc/paper/2007/hash/4b6538a44a1dfdc2b83477cd76dee98e-Abstract.html). Advances in Neural Information Processing Systems, 20.
- Hinton, G. E., Dayan, P., Frey, B. J. and Neal, R. M. (1995). [The wake-sleep algorithm for unsupervised neural networks](https://doi.org/10.1126/science.7761831). Science, 268(5214), 1158-1161.
- Jaynes, E. T. (2003). [Probability Theory: The Logic of Science](https://www.cambridge.org/9780521592710). Cambridge University Press.
- Jin, W., Barzilay, R. and Jaakkola, T. (2018). [Junction tree variational autoencoder for molecular graph generation](https://arxiv.org/abs/1802.04364). International Conference on Machine Learning.
- Kingma, D. P. and Welling, M. (2014). [Auto-encoding variational Bayes](https://arxiv.org/abs/1312.6114). International Conference on Learning Representations.
- Kingma, D. P. and Welling, M. (2019). [An introduction to variational autoencoders](https://arxiv.org/abs/1906.02691). Foundations and Trends in Machine Learning, 12(4), 307-392.
- Kristiadi, A., Strieth-Kalthoff, F., Skreta, M., Poupart, P., Aspuru-Guzik, A. and Pleiss, G. (2024). [A sober look at LLMs for material discovery: Are they actually good for Bayesian optimization over molecules?](https://arxiv.org/abs/2402.05015) International Conference on Machine Learning.
- Kusner, M. J., Paige, B. and Hernández-Lobato, J. M. (2017). [Grammar variational autoencoder](https://arxiv.org/abs/1703.01925). International Conference on Machine Learning.
- Lawrence, N. D. (2003). [Gaussian process latent variable models for visualisation of high dimensional data](https://papers.nips.cc/paper_files/paper/2003/hash/9657c1fffd38824e5ab0472e022e577e-Abstract.html). Advances in Neural Information Processing Systems, 16.
- Lee, S., Park, J., Chu, J., Yoon, M. and Kim, H. J. (2025). [Latent Bayesian optimization via autoregressive normalizing flows](https://arxiv.org/abs/2504.14889). International Conference on Learning Representations.
- Maus, N., Jones, H. T., Moore, J. S., Kusner, M. J., Bradshaw, J. and Gardner, J. R. (2022). [Local latent space Bayesian optimization over structured inputs](https://arxiv.org/abs/2201.11872). Advances in Neural Information Processing Systems, 35.
- Moss, H. B., Ober, S. W. and Diethe, T. (2025). [Return of the latent space COWBOYS: Re-thinking the use of VAEs for Bayesian optimisation of structured spaces](https://proceedings.mlr.press/v267/moss25a.html). International Conference on Machine Learning, PMLR 267, 44956-44970.
- Notin, P., Hernández-Lobato, J. M. and Gal, Y. (2021). [Improving black-box optimization in VAE latent space using decoder uncertainty](https://arxiv.org/abs/2107.00096). Advances in Neural Information Processing Systems, 34.
- Ranković, B. and Schwaller, P. (2023). [BoChemian: Large language model embeddings for Bayesian optimization of chemical reactions](https://neurips.cc/virtual/2023/78776). NeurIPS 2023 Workshop.
- Ranković, B., Griffiths, R.-R. and Schwaller, P. (2026). [Large language models as uncertainty-calibrated optimizers for experimental discovery](https://doi.org/10.1038/s42256-026-01283-z). Nature Machine Intelligence, 8, 1466-1477.
- Rezende, D. J., Mohamed, S. and Wierstra, D. (2014). [Stochastic backpropagation and approximate inference in deep generative models](https://arxiv.org/abs/1401.4082). International Conference on Machine Learning.
- Rybicki, G. B. and Press, W. H. (1992). [Interpolation, realization, and reconstruction of noisy, irregularly sampled data](https://doi.org/10.1086/171845). The Astrophysical Journal, 398, 169-176.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347.
- Sin, J. W., Segura, D. M., Ranković, B., Chau, S. L., Lutz, M. D. R., Anelli, A., Burwood, R. P., Püntener, K., Notheis, M. J., Bigler, R. and Schwaller, P. (2026). [Dynamic language model representations for multi-objective reaction optimisation](https://arxiv.org/abs/2609.11790). arXiv:2609.11790.
- Snoek, J. (2013). [Bayesian Optimization and Semiparametric Models with Applications to Assistive Technology](https://hdl.handle.net/1807/43732). PhD thesis, University of Toronto.
- Snoek, J., Adams, R. P. and Larochelle, H. (2012). [Nonparametric guidance of autoencoder representations using label information](https://www.jmlr.org/papers/v13/snoek12a.html). Journal of Machine Learning Research, 13(83), 2567-2588.
- Stanton, S., Maddox, W., Gruver, N., Maffettone, P., Delaney, E., Greenside, P. and Wilson, A. G. (2022). [Accelerating Bayesian optimization for biological sequence design with denoising autoencoders](https://arxiv.org/abs/2203.12742). International Conference on Machine Learning.
- Tripp, A., Daxberger, E. and Hernández-Lobato, J. M. (2020). [Sample-efficient optimization in the latent space of deep generative models via weighted retraining](https://arxiv.org/abs/2006.09191). Advances in Neural Information Processing Systems, 33.
- Urtasun, R. and Darrell, T. (2007). [Discriminative Gaussian process latent variable model for classification](https://doi.org/10.1145/1273496.1273613). International Conference on Machine Learning.
- Weinberger, K. Q. and Saul, L. K. (2009). [Distance metric learning for large margin nearest neighbor classification](https://www.jmlr.org/papers/v10/weinberger09a.html). Journal of Machine Learning Research, 10(9), 207-244.
- White, T. (2016). [Sampling generative networks](https://arxiv.org/abs/1609.04468). arXiv:1609.04468.
- Willis, S., Duckworth, P., Simons, J., Kalisz, A., Sinkovics, K., Ghenassia, N., Surana, S., Oldroyd, H. T., Stere, A. I., Margineantu, D. D., Ek, C. H., Moss, H. and Bodin, E. (2025). [Sample-efficient optimisation over the outputs of generative models](https://arxiv.org/abs/2509.23800). arXiv:2509.23800.
- Wilson, A. G., Hu, Z., Salakhutdinov, R. and Xing, E. P. (2016). [Deep kernel learning](https://arxiv.org/abs/1511.02222). Artificial Intelligence and Statistics.
- Xing, E. P., Ng, A. Y., Jordan, M. I. and Russell, S. (2002). [Distance metric learning with application to clustering with side-information](https://papers.nips.cc/paper_files/paper/2002/hash/c3e4035af2a1cde9f21e1ae1951ac80b-Abstract.html). Advances in Neural Information Processing Systems, 15.
