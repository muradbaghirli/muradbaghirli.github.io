---
title: "Tree-Ring Watermarks: Why Transform Random Noise into Fourier Space?"
date: 2026-12-17
description: "How Tree-Ring watermarks diffusion images by drawing rings in the noise's Fourier transform, and why that survives edits a classic watermark doesn't."
extra:
  local_image: "blog/tree-ring-watermarks/thumbnail.png"
  social_media_card: "social.jpg"
  reading_time: 30
  katex: true
  toc: true
  stylesheets: ["blog/tree-ring-watermarks/widgets.css"]
---

[Tree-Ring Watermarks](https://arxiv.org/abs/2305.20030) (Wen, Kirchenbauer, Geiping and Goldstein, NeurIPS 2023) watermarks images from a diffusion model without ever touching the image. It hides a secret key in the random noise the model starts from. To check an image later, you run the model backwards, recover that starting noise, and look for the key.

<figure class="tr-hook-fig">
<img src="thumbnail.png" width="600" height="600" alt="A grid of noise in teal and blue squares. In the middle, a set of rings shows through the noise, circled with a dashed orange line.">
<figcaption>The watermark is a ring pattern hidden in the noise’s Fourier transform.</figcaption>
</figure>

However, the key is not written into the noise directly. It is written into the noise's **Fourier transform**, as a set of rings. This post is about that one decision. By the end you will have attacked the watermark yourself, and seen why the rings survive edits that destroy a classic "post-hoc" watermark. If the Fourier transform is new to you, don't worry. The section *Fourier transform in images* explains what it means for a picture, right before we hide the key in the noise's Fourier transform.

## Why watermark generated images?

Diffusion models make images that are hard to tell from real photos. That makes fake evidence, misinformation and copyright misuse cheap. A watermark helps show where an image came from.

The most naive watermark is visible text on the image, like a photographer's name in the corner. It is easy to read, but it covers part of the image, and anyone can crop it out or paint over it.

A useful watermark has to be:

- **invisible**, so you can't see it in the image,
- **quality-preserving**, so the model's images are as good as without it,
- **robust**, so it survives common edits such as crops, compression and filters.

These edits are not always innocent. Someone can rotate an image by just one degree, too little for most people to notice, to break the watermark on purpose, and then claim the image is real or their own work. That is why such edits are called **attacks**.

The classic approach is post-hoc: generate the image, then hide a few bits in it. A common example is **DwtDct**, which early Stable Diffusion releases used through the [invisible-watermark](https://github.com/ShieldMnt/invisible-watermark) library. It cuts the image's color information into a grid of small blocks, takes the frequencies of each block, and nudges the strongest one up or down into a slot that stands for 0 or 1. Each bit is repeated across many blocks and read back by majority vote.

So DwtDct works with frequencies too, but local ones, and that makes it fragile. Rotate or crop the image slightly and the grid no longer lines up. Blur, compress or brighten it and the values leave their slots. In the paper's benchmark its detection score (AUC) averages 0.574, barely better than a coin flip (0.5). You will break it yourself further down.

## The Tree-Ring idea

A diffusion model generates an image by starting from pure random noise and removing a little of it at a time, guided by the prompt, until a clean image is left. The procedure that carries out these steps is called a **sampler**.

Tree-Ring uses a property of samplers like DDIM: they are deterministic. The same starting noise always produces the same image, and the process can be approximately run in reverse (**DDIM inversion**) to get from an image back to its noise.

So instead of generating the image and *then* watermarking it, as DwtDct does, Tree-Ring watermarks the starting noise *before* the image is generated:

1. Sample the starting noise $x_T$, as usual.
2. Take its Fourier transform and write a ring-shaped key into a small circle at the center.
3. Transform back. This is the watermarked starting noise.
4. Generate the image normally.

**Notice how the model itself is not changed at all:** no retraining, no fine-tuning, no extra network. Only the starting noise is modified with a watermark. After the inverse Fourier transform it still looks like ordinary noise, so the model generates an image from it as usual.

To detect: invert the image back to its noise (with an empty prompt, since you don't know the original one), take the Fourier transform, and check whether the rings inside the circle still match the key.

<span class="loss-spike" data-strength="0.5"></span>The paper's overview figure shows the whole loop. Click on the figure to go through the steps.

<figure class="tr-paper-fig">
<img class="dimmable-image" src="tree-ring-pipeline.webp" data-blank="tree-ring-pipeline-blank.webp" width="1600" height="909" loading="lazy" alt="Diagram of the Tree-Ring pipeline in three boxes. Generation: starting noise, FFT, a ring-shaped key written into the center of the Fourier map, inverse FFT, watermarked noise, then DDIM produces an image of a teddy bear in front of the US Capitol. Attack: the same image upside down and degraded. Detection: DDIM inversion and an FFT give a Fourier map with faint rings, and its distance to the key is compared with a threshold.">
<figcaption>The Tree-Ring pipeline: generation, attack, detection. Figure 1 of <a href="https://arxiv.org/abs/2305.20030">Wen et al. (2023)</a>, from the paper's <a href="https://github.com/YuxinWenRick/tree-ring-watermark">official repository</a> (MIT license).</figcaption>
</figure>

The top row (**Generation**) is steps 1 to 4: the noise, its Fourier map with the key written into the center, the watermarked noise, and the image DDIM makes from it, here for the prompt "A Teddy bear in Washington DC". The red box (**Attack**) is whatever happens to the image afterward. In this example it is turned upside down and visibly degraded. This is a very strong attack, far beyond what people would normally do to an image, and the paper uses it to show how robust the rings are. The bottom row (**Detection**) runs from right to left: DDIM inversion with an empty prompt takes the attacked image back to an estimate of the noise, its Fourier map still shows the rings, and the image counts as watermarked if the distance between that circle and the key is below a threshold $\tau$.

<span id="loss-knee"></span>That leaves the question this post is about: why do steps 2 and 3 go through Fourier space? Why not write the key into the noise directly?

## Fourier transform in images

The Fourier transform describes an image as a sum of **waves**. Here a wave just means a striped brightness pattern: light and dark bands that blend smoothly into each other and repeat. Each wave has four settings: how many stripes (frequency), which way they run (direction), how strong they are (contrast), and where the bands sit (phase).

The important part: the transform doesn't search the photo for waves. It works with a fixed set of stripe patterns, one for every possible frequency and direction, and measures how much of each the photo contains. It multiplies the photo by a pattern pixel by pixel and adds everything up: a big number means the photo looks like those stripes, a number near zero means it doesn't.

Put every measurement on a grid and you get the **Fourier map**:

- the center holds the slow, wide stripes (low frequencies): overall brightness and large shapes,
- the outer region holds the fast, thin stripes (high frequencies): edges, texture, noise,
- the direction from the center is the direction of the stripes.

The figure below does this one pattern at a time, on a blue jay in front of Baku's Flame Towers that I generated with Nano Banana 3. Being AI-generated, it already carries Google's invisible SynthID watermark (more on it in the last section). For simplicity, we will ignore it.

Each pattern is measured twice, a quarter stripe apart, and those two numbers tell both how strong the pattern is and where it fits best (the phase). Together, the two numbers form one complex number: the first is its real part, the second its imaginary part. Writing them as one number is more than bookkeeping: complex numbers multiply by rotating, so the pair works like an arrow. Its length is how strong the pattern is, its direction is the phase, and shifting the image only turns the arrow.

The figure draws the stripes at that best position. Panel 3 is the image multiplied by the stripes, with gray meaning zero, and the sum of all its pixels becomes one point on the map. Repeat that for every pattern and the map is complete. When the figure comes into view, it does exactly that: it builds the whole map in ten seconds, from the center outward (press **build again** to replay it). Then choose a stripe pattern with the sliders, or click anywhere on the map.

<span class="loss-spike" data-strength="0.5"></span>The maps here, and the noise further down, use a blue-to-yellow color scale like the one in the paper's figures. Here dark blue means small values and pale yellow large ones.

<div class="tr-widget" data-widget="fourier-how" data-photo="baku-blue-jay.jpg"><p>Interactive figure: needs JavaScript.</p></div>

As mentioned earlier, the center of the map holds the slow, wide stripes and the outer region the fast, thin ones. Photos are mostly smooth shapes, so their maps are bright in the center and dark outside.

This map also has a <span class="tr-hint" data-hint="streak">bright vertical streak</span> through the center. It does not come from the bird or the towers. The transform treats the image as if it repeated forever like tiles, so the bottom edge meets the top edge. Here that puts dark trees right next to bright sky, and describing such a sudden jump takes waves of every frequency. The left and right edges look alike, so there is almost no horizontal streak. In most photos both pairs of edges differ, and the map shows a bright cross (+).

Now rotate the same image and watch the map. While the image is turned, its black corners add streaks of their own, because they are sharp edges too. Then shrink the circle and switch between keeping what is inside it and keeping what is outside: the frequencies you throw away fade out on the map.

<div class="tr-widget" data-widget="fourier-basics" data-photo="baku-blue-jay.jpg"><p>Interactive figure: needs JavaScript.</p></div>

Three things to notice, because the rest of the post depends on them:

1. Rotating the image rotates its map by the same angle.
2. Keeping only the center gives a blurry but recognizable image. Shrink the circle to a radius of 10 and you can still tell it is a bird in front of a bay, from less than 1% of the map. The low frequencies carry the structure.
3. Removing the center leaves only edges and texture, the part that blur and compression destroy first.

## Writing the key

The starting noise in Stable Diffusion is actually four noise maps: a 4×64×64 array of Gaussian random numbers, with four channels of 64×64 each. Tree-Ring watermarks only one of them (the official scripts use the last one for Rings) and leaves the other three as they are. That one channel is the noise you see in the figures below. Tree-Ring takes its Fourier transform $\mathcal{F}(x_T)$, picks a circle $M$ of radius $r$ around the center (the paper calls it the **mask**: it marks where the watermark goes), and replaces the values inside it with a key $k^{\ast}$ (what goes there):

<div class="tr-math">$$
\mathcal{F}(x_T)_i \sim
\begin{cases}
k^*_i & \text{if } i \in M \\[2pt]
\mathcal{N}(0, 1) & \text{otherwise}
\end{cases}
$$</div>

The paper tries three keys:

- **Zeros:** every value in the circle set to zero.
- **Rand:** the Fourier transform of a separate random noise sample, so the new values have the same statistics as the ones they replace.
- **Rings:** concentric rings of width one, each ring assigned a single value (a complex number taken from the Fourier transform of a random noise sample). This is the "Tree Ring" in the name, and the paper's main method.

Here are all four steps on real numbers. The orange dashed circle is *M*.

<div class="tr-widget" data-widget="embed"><p>Interactive figure: needs JavaScript.</p></div>

Panels 1 and 4 look like the same kind of static, and that is the point: the model should get something close to the noise it was trained on. How close depends on the key. The Fourier transform of Gaussian noise is itself Gaussian noise, so Rand, which swaps a patch of it for values of the same kind, changes nothing statistically. Zeros removes all the energy in the circle.

Rings sits in between, for a reason that is easy to miss. The noise has to be real numbers, and the Fourier transform of real numbers is mirror-symmetric: the value at each frequency is the complex conjugate of the value at the opposite one. A ring holding the same complex value all the way around breaks that rule. So when the transform goes back to real noise, only the real part of each ring value survives. The imaginary part is dropped. On average that leaves the circle with about half the energy of ordinary noise.

The paper's image-quality scores follow the same order: FID 25.5 for Rand, 25.9 for Rings and 26.6 for Zeros (lower is better).

With Rings selected, look closely at the corners of panel 4 and you may spot faint circular ripples. That is not a bug. A pattern that is round in Fourier space is also round in pixel space: each ring of constant value becomes a ripple spreading out from the corner pixel (the transform's origin, so it wraps around to all four corners). It is small, about a quarter of the noise's spread near the corners and less elsewhere, so it mostly hides in the noise. Rand has no such structure, because its values are random. Neither does Zeros, because it only removes the noise that was there.

## Attack it yourself

Now the main experiment. Pick an attack and drag its strength. The same attack hits both watermarks: Tree-Ring and DwtDct, the post-hoc watermark from the start of the post. To keep things simple, the lab applies one attack at a time, as the paper's main tables do. Images shared online often go through several edits in a row, and the damage builds up. What you see:

- Tree-Ring (left): the attacked noise, its Fourier map, a close-up of the circle (the key, the same values after the attack, and the difference: dark blue where the key survived, pale yellow where it was lost), and the detection p-value underneath.
- DwtDct (right): the attacked image with a hidden 4-letter message, "Baku" (32 bits, 8 per letter), the bits it still reads back (one row per letter), and what they spell ("?" marks a group of 8 bits that is not a letter). Each bit is stored in 128 blocks and read back by majority vote. A gray tile is a bit read correctly and a blue one is a flipped bit. Each tile fades as its vote gets closer to a 50/50 split. The votes erode gradually, but the majority flips late and suddenly, so the bit count tends to jump from 32 straight down to about half.

The p-value is the chance that an image without the watermark would match the key this well. The smaller it is, the surer the detector, and the lab counts anything below 0.01 as found. How it is computed comes later.

The Rings / Rand switch changes which key is hidden. With Rings the difference is never all dark blue, even with no attack, because only the real part of each ring value was written into the noise. The imaginary part is missing from the start. The Tree-Ring side is also simulated: no diffusion model runs in your browser, so the attack is applied straight to the noise (more on that below the lab). The image on the right still shows what each attack does to a picture.

<span class="loss-spike" data-strength="1.1"></span>Every attack starts switched off, so both watermarks are found. The "paper" mark on each slider shows the strength used in the paper's benchmark.

<div class="tr-widget" data-widget="attack-lab" data-photo="baku-blue-jay.jpg"><p>Interactive figure: needs JavaScript.</p></div>

With no watermark at all, a fresh noise sample gets a p-value that is just a random number between 0 and 1, usually far above the 0.01 cutoff. The lab's DwtDct reads the unwatermarked image as all 0s, which still matches 17 of the 32 hidden bits, because about half of the bits in "Baku" are 0. A broken DwtDct watermark collapses the same way, which is why its count drops to about 17 and not to 0.

Note: a browser can't run Stable Diffusion, so the Tree-Ring side is a simulation. It applies each attack straight to the watermarked noise, as if DDIM inversion recovered the noise perfectly, and some attacks are simplified (rotation, for example, turns about a corner pixel instead of the image center). So the lab shows how each attack works, but its numbers won't match the paper's exactly.

The DwtDct side is a real watermark on a real generated image with real attacks. It follows the method as the library documents it.

The lab's results at the paper's strength for each attack (✓ means the watermark is found):

| Attack, at the paper's strength | What it does to the Fourier map | Rings | Rand | DwtDct |
|---|---|---|---|---|
| Rotation 75° | rotates it | ✓ | <span class="tr-x">✗</span> | <span class="tr-x">✗</span> |
| JPEG, quality 25 | removes the outer region | ✓ | ✓ | <span class="tr-x">✗</span> |
| Crop, keep 75% | squeezes it, shifts phases | ✓ | <span class="tr-x">✗</span> | <span class="tr-x">✗</span> |
| Blur, radius 4 px | fades the outer region | ✓ | ✓ | <span class="tr-x">✗</span> |
| Noise, σ = 0.1 | adds a little everywhere | ✓ | ✓ | <span class="tr-x">✗</span> |
| Brightness ×6 | scales every value | ✓ | ✓ | <span class="tr-x">✗</span> |

## How detection decides

To check an image, Tree-Ring inverts it to recover the noise $x^{\prime}_T$ and measures how far its Fourier values inside the circle are from the key:

<div class="tr-math">$$
d = \frac{1}{|M|} \sum_{i \in M} \left| k^*_i - \mathcal{F}(x'_T)_i \right|
$$</div>

This is the average of the difference panel in the lab. A raw distance has no obvious threshold, so the paper turns it into a **p-value**: the chance that an unwatermarked image would match the key this closely by luck. Flag the image when p is below, say, 0.01, and you wrongly accuse only about 1 in 100 clean images.

## Why rings, and not random values?

Set the attack to Rotation, switch the key from Rings to Rand, and drag the slider. Both keys live in the same Fourier space, at the same place, but only one survives.

Rotation rotates the Fourier map, so a random pattern inside the circle rotates with it, and every value ends up in the wrong place. A ring has the same value all the way around, so rotating it changes nothing. The paper's benchmark shows the same gap: under rotation, Rand drops to an AUC of 0.486 (no better than guessing), while Rings stays at 0.935.

So Fourier space doesn't make a watermark robust by itself. It makes the effect of common edits **predictable**: rotation is a rotation, blur and JPEG eat the outside, brightness scales every value. That predictability lets you design a key built to survive them. Concentric rings at low frequencies are that design.

A key written straight into the noise would have neither property. Each value sits at one pixel, so rotating or cropping moves it somewhere the detector doesn't look, and random pixel-by-pixel values are exactly the fine detail that blur and JPEG remove.

A natural question at this point: what if you edit the image so heavily that even the low frequencies change? Then the rings are gone, but so is most of the image. The low frequencies carry its overall layout and large shapes, which is what the image shows. An edit that scrambles them (extreme blur, heavy noise, a nearly black image) leaves nothing worth tracing. That is the bargain Tree-Ring makes: the watermark lives in the same place as the content, so with ordinary edits you can't remove one without ruining the other. DwtDct offers no such bargain. A one-degree rotation or a slight crop, invisible to a viewer, already breaks it.

One caveat: some edits change the low frequencies a lot and still leave the image looking fine. Rotation turns them and cropping squeezes them. That is why the shape of the key matters as much as its location: Rand sits in the same low frequencies and still dies under rotation.

And this argument covers everyday edits, not determined attackers. Someone who wants the watermark gone can rebuild the noise without visibly changing the image, which the last section comes back to.

## Limits

- Only the model owner can check. Detection needs the model (for inversion) and the secret key.
- It needs a deterministic, invertible sampler like DDIM.
- The simulation above is mostly generous to Tree-Ring (see the note under the lab). Real DDIM inversion is approximate, so real recovered rings are noisier than here, although the paper's numbers show they still hold up: an AUC of 0.975 averaged over the clean case and six attacks, against 0.574 for DwtDct.
- Robust is not the same as secure. Tree-Ring survives everyday edits, but a determined attacker can remove or even forge it (next section).

## What came after

Tree-Ring is from 2023, which is a long time ago in this field. Its core move, hiding the watermark in the starting noise and checking by inversion, became a whole family of methods, and that family also became a target.

**Better keys.** [RingID](https://arxiv.org/abs/2404.14055) (ECCV 2024) makes Tree-Ring reliable at telling which user made an image, when the company running the model gives each user their own key, even after common edits like rotation or JPEG compression. [Gaussian Shading](https://arxiv.org/abs/2404.04956) (CVPR 2024) drops the rings and encodes bits by choosing which half of the Gaussian each noise value comes from, so the noise is indistinguishable from ordinary Gaussian noise. [PRC watermarks](https://arxiv.org/abs/2410.07369) (ICLR 2025) go further: they are designed so that, without the key, no efficient algorithm can tell watermarked images from ordinary ones, even after seeing many of them.

**Attacks.** The inversion that makes detection possible also helps attackers: the detector only checks the noise it recovers, so an attacker can adjust an image until that noise matches the key, or stops matching. From a single watermarked image, [Müller et al.](https://arxiv.org/abs/2412.03283) (CVPR 2025) forge or remove the watermark using an unrelated public model. [Jain et al.](https://arxiv.org/abs/2504.20111) (2025) need only a similar VAE, and [A Crack in the Bark](https://arxiv.org/abs/2506.10502) (USENIX Security 2025) removes Tree-Ring using the model's public VAE. The first two also break Gaussian Shading, so the rings aren't the weak point. [Yang et al.](https://proceedings.neurips.cc/paper_files/paper/2024/hash/67b2e2e895380fa6acd537c2894e490e-Abstract.html) (NeurIPS 2024) needed no model at all: averaging many Tree-Ring images reveals the shared pattern, which can be subtracted to remove the watermark or added to forge it.

**Avoiding inversion.** Inversion takes as long as generation. Methods such as [GROW](https://openaccess.thecvf.com/content/CVPR2026/html/Luo_GROW_Watermark_Generation_with_Progressive_Guidance_for_Diffusion_Models_CVPR_2026_paper.html) (CVPR 2026) instead guide the generation toward a watermark that can be read without inverting.

<span id="loss-minimum"></span>**What is deployed.** Large providers use learned pixel watermarks instead. Google's [SynthID](https://arxiv.org/abs/2510.09263), the watermark in the blue jay image, is a learned version of the DwtDct idea: one network adds the mark to the finished image, another reads it back, and both are trained on edited images. Google says it has marked [over 180 billion images and videos](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/synth-id-ai-content/).

None of this makes Tree-Ring's main lesson outdated. Every method above still has to answer, by design or by training, the same question Tree-Ring answered with Fourier space: in which space do common edits act predictably, so that a signal written there survives them?

---

This post is based on my presentation of the paper for the course "Generative Vision: The Art and Science of Visual Synthesis" at Johns Hopkins University.

<div class="post-appendix">
<div class="appendix-row">
<p class="appendix-label">References</p>
<div class="appendix-body">

- Wen, Kirchenbauer, Geiping, Goldstein. [Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust](https://arxiv.org/abs/2305.20030). NeurIPS 2023. [Code](https://github.com/YuxinWenRick/tree-ring-watermark).
- [invisible-watermark](https://github.com/ShieldMnt/invisible-watermark), the library whose DwtDct method the attack lab follows, as documented.
- Pipeline figure: Figure 1 of Wen et al., from the official repository (MIT license, © 2023 Yuxin Wen), resized, split into steps, with the background removed.
- Blue jay image: generated by me with Nano Banana 3, cropped to a square.

</div>
</div>
</div>

<script src="widgets.js" defer></script>
