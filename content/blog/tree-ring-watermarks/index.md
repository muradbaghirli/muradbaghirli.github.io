---
title: "Tree-Ring Watermarks: Why Transform Random Noise into Fourier Space?"
date: 2026-12-17
description: "How Tree-Ring watermarks diffusion images by drawing rings in the noise's Fourier transform, and why that survives edits a classic watermark doesn't."
extra:
  katex: true
  toc: true
  stylesheets: ["blog/tree-ring-watermarks/widgets.css"]
---

[Tree-Ring Watermarks](https://arxiv.org/abs/2305.20030) (Wen, Kirchenbauer, Geiping and Goldstein, NeurIPS 2023) watermarks images from a diffusion model without ever touching the image. It hides a secret key in the random noise the model starts from. To check an image later, you run the model backwards, recover that starting noise, and look for the key.

However, the key is not written into the noise directly. It is written into the noise's **Fourier transform**, as a set of rings. This post is about that one decision. By the end you will have attacked the watermark yourself, and seen why the rings survive edits that destroy a classic "post-hoc" watermark.

## Why watermark generated images?

Diffusion models make images that are hard to tell from real photos. That makes fake evidence, misinformation and copyright misuse cheap. A watermark helps show where an image came from.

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

The paper's overview figure shows the whole loop. Click on the figure to go through the steps.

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

The maps here, and the noise further down, use a blue-to-yellow color scale like the one in the paper's figures. Here dark blue means small values and pale yellow large ones.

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

- Tree-Ring (left): the attacked noise, its Fourier map, and a close-up of the circle (the key, the same values after the attack, and the difference: dark blue where the key survived, pale yellow where it was lost). With Rings the difference is never all dark blue, even with no attack, because only the real part of each ring value was written into the noise. The imaginary part is missing from the start. This side is simulated: no diffusion model runs in your browser, so the attack is applied straight to the noise (more on that below the lab). Underneath is the detection p-value: the chance that an image without the watermark would match the key this well. The smaller it is, the surer the detector, and the lab counts anything below 0.01 as found. How it is computed comes later. The Rings / Rand switch changes which key is hidden.
- DwtDct (right): the attacked image with a hidden 4-letter message, "Baku" (32 bits, 8 per letter), the bits it still reads back (one row per letter), and what they spell. Each bit is stored in 128 blocks and read back by majority vote. A flipped bit turns blue, and each tile fades as its vote gets closer to a 50/50 split. The votes erode gradually, but the majority flips late and suddenly, so the bit count tends to jump from 32 straight down to about half.

Every attack starts switched off, so both watermarks are found. The "paper" mark on each slider shows the strength used in the paper's benchmark.

<div class="tr-widget" data-widget="attack-lab" data-photo="baku-blue-jay.jpg"><p>Interactive figure: needs JavaScript.</p></div>

For comparison, here is what "no watermark" looks like to each detector. A fresh noise sample scores p = 0.662 against the Rings key. The lab's DwtDct reads the unwatermarked image as all 0s, which still matches 17 of the 32 hidden bits, because about half of the bits in "Baku" are 0. A broken DwtDct watermark collapses the same way, which is why its count drops to about 17 and not to 0.

One honesty note: a browser can't run Stable Diffusion, so the Tree-Ring side is a **simulation**. It applies each attack straight to the watermarked noise, as if DDIM inversion recovered the noise perfectly. Here is what that idealizes or leaves out:

- **Rotation** turns the noise about the transform's origin, a corner pixel. That rotates the Fourier map and adds no phase change. The only loss is from resampling the grid. A real image rotates about its center, which also slides the content sideways, and a slide changes the phase of every Fourier value. With a center rotation in this simulation, Rings still passes at about two thirds of the angles (at 75°, p ≈ 10<sup>−6</sup> in place of 10<sup>−38</sup>) but fails in four bands, around 30°, 60°, 120° and 150°.
- **JPEG, blur and pixel noise** are applied at 8× resolution, the way Stable Diffusion's latent relates to its pixels, and then averaged back down. Each noise value is the average of one 8×8 block of pixels, and that average is what JPEG keeps most accurately. So JPEG barely moves the p-value at any quality, and noise at the paper's strength only takes it from 10<sup>−90</sup> to 10<sup>−88</sup>. The fade on the map at the first slider step comes from the resampling, not from the attack. In the paper, noise costs more than that: it is the second-worst attack for Rings (AUC 0.944).
- **Brightness** is modeled as scaling the noise, so every Fourier value scales with it. The paper's own argument is about adding a constant, which changes only the zero-frequency value.
- **Crop & scale** copies the official code's 3:4 crop, but always centered, where the benchmark picks a random position. With random positions, about 6 in 10 watermarked samples pass the lab's test at the paper's 25%. Centered, none do.

The DwtDct side is a real watermark on a real generated image with real attacks. It follows the method as the library documents it. The library's actual code skips the DCT step and reads back less reliably (28 of the 32 bits on this image before any attack), so the lab is kinder to DwtDct than the real code is. One small difference: the Tree-Ring benchmark code lets noisy pixels wrap around from white to black, and the lab clips them, as the paper describes.

What each attack does in Fourier space, and what that means for each watermark:

| Attack | What happens to the Fourier map | Tree-Ring key | DwtDct bits |
|---|---|---|---|
| Rotation | rotates by the same angle | rings look the same at every angle | blocks misaligned, bits lost |
| JPEG | outer region (fine detail) thrown away | sits in the center, mostly survives | survives mild compression, then fails |
| Crop & scale | zooms in, so the map squeezes toward the center. The content also slides, which changes every phase | survives mild crops, then fails the lab's test (see below) | blocks misaligned after a few percent |
| Blur | outer region fades | center barely touched | survives slight blur, then coefficients shift out of their slots |
| Noise | small error added everywhere | small error per value | survives light noise |
| Brightness | every value is multiplied by the same factor | rings keep their shape but not the key's size, so the match weakens steadily | values move out of their slots |

Crop & scale deserves a closer look, because at the paper's strength the lab says "watermark lost" while the paper reports an AUC of 0.961 for Rings. The official code cuts out a 3:4 rectangle with 75% of the area (75% of the width, the full height) and stretches it back to a square. Two things happen to the Fourier map. It is squeezed sideways to 75% of its width, so ring values slide onto smaller rings. And because the stretch is centered on the image while the transform's origin is a corner pixel, the content also slides sideways, which changes the phase of every Fourier value. The detector compares complex values, phase included. Here the squeeze alone weakens the match a lot (p goes from 10<sup>−90</sup> to about 10<sup>−7</sup>) but leaves it detectable, and the slide is what finishes it. The rings pass the lab's test up to about a 15% crop.

The other half of the answer is that the lab and the paper measure different things. The lab asks whether one image gets p < 0.01. The paper's AUC asks whether watermarked images sit closer to the key than clean ones do. Measured that way, this same simulation separates the two perfectly at a 25% crop (AUC 1.000 over 400 watermarked and 400 clean noise samples), although not one of them passes p < 0.01.

How can the distance still separate them when the pattern no longer matches? Because of the real-part effect from earlier. The embedded rings carry about half the energy of ordinary noise, so a watermarked sample has smaller values in the circle and sits closer to the key in raw distance, whatever happens to the pattern. The p-value divides by the measured spread of those values, so it doesn't see this. [RingID](https://arxiv.org/abs/2404.14055) reports the same about the real method: part of Tree-Ring's robustness comes from the change it makes to the noise's distribution, apart from pattern matching.

So this row is not a failure of Tree-Ring: the lab's rule is a stricter test than the paper's. DwtDct fails either way: a crop of a few percent already misaligns its blocks.

## Why rings, and not just "Fourier space"?

Set the attack to Rotation, switch the key from Rings to Rand, and drag the slider. Both keys live in the same Fourier space, at the same place, but only one survives.

Rotation rotates the Fourier map, so a random pattern inside the circle rotates with it, and every value ends up in the wrong place. A ring has the same value all the way around, so rotating it changes nothing. The paper's benchmark shows the same gap: under rotation, Rand drops to an AUC of 0.486 (no better than guessing), while Rings stays at 0.935.

That is the idea, and the lab shows it in its cleanest form. Two caveats, both from the notes above. The lab rotates about the transform's origin, where the argument holds. A real rotation about the image's center also changes phases, so real rings match less cleanly. And the paper's number measures the gap, not its cause. Part of it is the missing energy of the Rings key: in this simulation, at the angles where a center rotation breaks the pattern, the raw distance still separates watermarked from clean noise perfectly.

So Fourier space doesn't make a watermark robust by itself. It makes the effect of common edits **predictable**: rotation is a rotation, blur and JPEG eat the outside, brightness scales every value. That predictability lets you design a key built to survive them. Concentric rings at low frequencies are that design.

A key written straight into the noise would have neither property. Each value sits at one pixel, so rotating or cropping moves it somewhere the detector doesn't look, and random pixel-by-pixel values are exactly the fine detail that blur and JPEG remove.

A natural question at this point: what if you edit the image so heavily that even the low frequencies change? Then the rings are gone, but so is most of the image. The low frequencies carry its overall layout and large shapes, which is what the image shows. An edit that scrambles them (extreme blur, heavy noise, a nearly black image) leaves nothing worth tracing. That is the bargain Tree-Ring makes: the watermark lives in the same place as the content, so you can't remove one without ruining the other.

Two caveats keep this honest. First, the benchmark edits are not subtle: a 75° rotation, JPEG at quality 25 and a 25% crop are all clearly visible. The target is edits that change how an image looks but keep what it shows. Second, some of those edits do change the low frequencies, a lot. Rotation turns them and cropping squeezes them, yet the image looks fine. That is why the shape of the key matters as much as its location: Rand sits in the same low frequencies and still dies under rotation.

And this argument covers everyday edits, not determined attackers. Someone who wants the watermark gone can rebuild the noise without visibly changing the image, which the last section comes back to.

## How detection decides

To check an image, Tree-Ring inverts it to recover the noise *x*′<sub>T</sub> and measures how far its Fourier values inside the circle are from the key:

<div class="tr-math">$$
d = \frac{1}{|M|} \sum_{i \in M} \left| k^*_i - \mathcal{F}(x'_T)_i \right|
$$</div>

A raw distance needs a threshold that has no obvious meaning, so the paper also turns it into a **p-value**. If the image is not watermarked, the recovered noise is ordinary Gaussian noise, and the (squared, normalized) distance to the key follows a known distribution, a noncentral χ². The p-value is the chance that an unwatermarked image would match the key this closely by luck. Flag the image when p is below, say, 0.01, and in theory you wrongly accuse about 1 in 100 clean images. Treat that as a rough guide: in this post's simulation the actual rate is well under 1 in 100 for the Rings key and 2 to 3 in 100 for Rand. That is the p-value shown in the attack lab. Across the four examples in the paper's Figure 3, clean images give p between 0.15 and 0.91, watermarked ones between 10<sup>−19</sup> and 4 × 10<sup>−60</sup>, and attacked ones between 3 × 10<sup>−5</sup> and 7 × 10<sup>−16</sup>.

## Limits

- Only the model owner can check. Detection needs the model (for inversion) and the secret key.
- It needs a deterministic, invertible sampler like DDIM.
- The simulation above is mostly generous to Tree-Ring (see the note under the lab). Real DDIM inversion is approximate, so real recovered rings are noisier than here, although the paper's numbers show they still hold up: an AUC of 0.975 averaged over the clean case and six attacks, against 0.574 for DwtDct.
- Robust is not the same as secure. Tree-Ring survives everyday edits, but a determined attacker can remove or even forge it (next section).

## What came after

Tree-Ring is from 2023, which is a long time ago in this field. Its core move, hiding the watermark in the starting noise and checking by inversion, became a whole family of methods. That family also became a target.

**Better keys.** [RingID](https://arxiv.org/abs/2404.14055) (2024) keeps the Fourier rings but spreads keys over several channels, so a provider can tell which key, and therefore which user, made an image. It is also the paper that pointed out the energy effect described above. [Gaussian Shading](https://arxiv.org/abs/2404.04956) (CVPR 2024) drops the fixed pattern: it encodes bits into the noise so that it stays exactly Gaussian, with no quality cost. [PRC watermarks](https://arxiv.org/abs/2410.07369) (2024) go further and use pseudorandom codes, so that without the key, no efficient algorithm can tell watermarked images from ordinary ones (a cryptographic guarantee).

**Attacks.** The same inversion trick that makes detection possible also helps attackers. [Müller et al.](https://arxiv.org/abs/2412.03283) (2024) showed that an attacker doesn't need the provider's model: an unrelated public model, even one with a different architecture, and a single watermarked image are enough to copy the watermark onto other images (forgery) or to remove it. [Later work](https://arxiv.org/abs/2504.20111) also forges and removes from a single watermarked image, against Tree-Ring, RingID, WIND and Gaussian Shading, and [A Crack in the Bark](https://arxiv.org/abs/2506.10502) (2025) removes Tree-Ring using only the model's public VAE. A fixed ring pattern that sits far from typical noise is exactly what makes this easy.

**Avoiding inversion.** Inverting a diffusion model takes as long as generating with it, which is expensive at scale. Recent methods such as [GROW](https://openaccess.thecvf.com/content/CVPR2026/papers/Luo_GROW_Watermark_Generation_with_Progressive_Guidance_for_Diffusion_Models_CVPR_2026_paper.pdf) (CVPR 2026) guide the generation toward a watermark target instead, so detection doesn't need inversion.

<span id="loss-minimum"></span>**What is deployed.** In practice, large providers use learned pixel watermarks rather than Tree-Ring: Google's [SynthID](https://arxiv.org/abs/2510.09263) has marked over ten billion images and video frames, and Meta open-sourced [Video Seal](https://github.com/facebookresearch/videoseal). These are often paired with [C2PA](https://c2pa.org/) content credentials, signed metadata that records where an image came from.

None of this makes Tree-Ring's main lesson outdated. Every method above still has to answer the question this post started with: in which space do common edits act predictably, so that a signal written there survives them?

---

This post is based on my presentation of the paper for the course "Generative Vision: The Art and Science of Visual Synthesis" at Johns Hopkins University.

**References**

- Wen, Kirchenbauer, Geiping, Goldstein. [Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust](https://arxiv.org/abs/2305.20030). NeurIPS 2023. [Code](https://github.com/YuxinWenRick/tree-ring-watermark).
- [invisible-watermark](https://github.com/ShieldMnt/invisible-watermark), the library whose DwtDct method the attack lab follows, as documented.
- Pipeline figure: Figure 1 of Wen et al., from the official repository (MIT license, © 2023 Yuxin Wen), resized, split into steps, with the background removed.
- Blue jay image: generated by the author with Nano Banana 3, cropped to a square.

<script src="widgets.js" defer></script>
