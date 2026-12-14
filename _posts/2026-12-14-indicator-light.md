---
title: "Latent SSL doesn't touch grass: A toy example"
date: 2026-12-14 06:35:00 +0800
categories:
  - blog
excerpt: "A model can read two dials perfectly and still miss the rule connecting them."
---

<link rel="stylesheet" href="{{ '/assets/css/indicator-light.css' | relative_url }}">

*This post was written with AI assistance.*

**Latent self-supervised learning (SSL) can miss useful regularities in the data it sees.**

Once simple features let a model match its own targets perfectly, learning another rule can't lower the prediction loss.

Regularizers like SIGReg discourage giving every image the same output. They leave open which features to keep.

## A toy example with two dials

Both dials run from 0 to 7, then wrap to 0. B either matches A (**green** light) or sits one step ahead (**red** light). All valid pairs are equally likely.

{% include indicator-light.html method="setup" %}

We want the model to learn what the light means.

<ol class="dial-hierarchy" aria-label="From the needle pixels to the relationship between the dials">
  <li><strong>Pixels</strong>Two needles</li>
  <li><strong>Dial positions</strong>A = 1, B = 2</li>
  <li class="dial-goal"><strong>Relative position</strong>B is one step ahead</li>
</ol>

“One step ahead” describes both (1, 2) and (7, 0). The light signals this relationship in one bit.

## How the model sets its own targets

During training, the encoder sees two views of each panel. We flip one and tint it slightly, keeping both dials and the light visible.

[LeJEPA](https://arxiv.org/html/2511.08544v3#S5.SS1) averages the encoder's two outputs. The encoder tries to predict that average from each view. The **view-matching loss** is the mean squared distance from the outputs to that target.

Suppose the encoder learns to read the dials first.

{% include indicator-light.html method="lejepa" %}

Both views give the same readings. **The view-matching loss and its gradient are zero.**
{: #where-learning-can-stop}

## Why the indicator light is useful

Both readings together tell us the light's colour. Can the model use the light to recover a missing reading?

Compare two encoders. The first ignores the light. The second uses it to tell whether B is one step ahead.

**Predicting B is a separate test.** We crop out B, leaving A and the light visible. A new predictor must infer B from the frozen encoder's output alone.

{% include indicator-light.html method="rule" %}

The first encoder reports only A, leaving two equally likely values of B.

## Two mappings, the same SIGReg score
{: #what-regularization-leaves-open}

Both encoders can match the views perfectly. Does regularization favour either one?

LeJEPA's [SIGReg](https://arxiv.org/html/2511.08544v3#S4) encourages a standard Gaussian distribution of outputs.

On full panels, the first encoder uses A and B. The second uses A and the light. Either pair identifies the panel, so both encoders can assign each panel a distinct point.

{% include indicator-distribution.html %}

Here, both produce the same points equally often. **SIGReg has no reason to prefer the encoder that uses the rule.**

## The takeaway

**A model can match its own targets perfectly and still miss a useful rule.**

It is a bit puzzling to me why SSL research doesn't focus on architectures that don't need as much regularization or objectives that that don't have this central "not touching grass" issue that seems to be inherent to existing pure latent methods. 

This post uses a simpler example to illustrate the same underlying idea that Sobal et al. (2022) explore in [Joint Embedding Predictive Architectures Focus on Slow Features](https://arxiv.org/abs/2211.10831).

