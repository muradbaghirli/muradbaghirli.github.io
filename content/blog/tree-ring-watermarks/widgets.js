/* Interactive figures for "Why Tree-Ring hides its watermark in Fourier space".
   Vanilla JS, no dependencies. Everything is computed live in the browser.

   Widgets (mounted on <div class="tr-widget" data-widget="...">):
     fourier-how     one point of the map at a time: image x stripes, summed
     fourier-basics  rotate / low-pass a photo and watch its spectrum
     embed           noise -> FFT -> write a Rings / Rand / Zeros key -> inverse FFT
     attack-lab      the same attack against Tree-Ring and DwtDct, side by side
   Also: the paper's pipeline figure (figure.tr-paper-fig) is revealed step by step on click.

   Tree-Ring follows the official implementation (github.com/YuxinWenRick/tree-ring-watermark):
   64x64 latent, fftshift(fft2(x)), circular mask of radius r at the center, ring values taken
   from the FFT of a Gaussian, watermarked noise = real(ifft2(...)).
   Taking the real part matters for Rings: one complex value on a whole ring is not conjugate-
   symmetric, so real(...) keeps only its real part. The embedded circle then holds about half
   the energy of ordinary noise, and the distance to the (complex) key is not 0 even with no
   attack. The official code also takes real(...); its mask sits one row off-center (see TR_DY),
   so what survives there differs in detail.
   Simulation: there is no diffusion model here. The attack is applied to the watermarked noise
   directly, i.e. we assume DDIM inversion recovers the noise perfectly. Image-scale attacks
   (JPEG, blur, pixel noise) are applied at 8x resolution, like Stable Diffusion's VAE. Known
   idealizations, all stated in the post: rotation is about the DFT origin (no phase change),
   and JPEG / pixel noise barely change the 64x64 array, because each value is the mean of one
   8x8 pixel block, which is what JPEG preserves best.

   DwtDct follows the "dwtDct" method as invisible-watermark documents it (the "Frequency
   Methods" wiki page of github.com/ShieldMnt/invisible-watermark): YUV, U channel only, 1-level
   Haar DWT, 4x4 DCT blocks on the approximation band, the largest AC coefficient quantised with
   step 36 to carry one bit; 32-bit message repeated (4,096 blocks, 128 votes per bit).
   The library's code (imwatermark/maxDct.py) skips the DCT: it quantises the largest entry of
   the raw 4x4 wavelet block, which reads back less reliably (28/32 on the post's photo before
   any attack). The post says so. */
(function () {
  "use strict";

  /* ---------------------------------------------------------------- utils */

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(seed) {
    var r = mulberry32(seed), spare = null;
    return function () {
      if (spare !== null) { var s = spare; spare = null; return s; }
      var u = 0; while (u === 0) u = r();
      var v = r(), m = Math.sqrt(-2 * Math.log(u));
      spare = m * Math.sin(2 * Math.PI * v);
      return m * Math.cos(2 * Math.PI * v);
    };
  }
  function randn(n, seed) {
    var g = gaussian(seed), a = new Float64Array(n);
    for (var i = 0; i < n; i++) a[i] = g();
    return a;
  }
  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

  function h(tag, attrs, kids) {
    var e = document.createElement(tag);
    if (attrs) for (var k in attrs) {
      if (k === "class") e.className = attrs[k];
      else if (k === "text") e.textContent = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    (kids || []).forEach(function (c) { if (c) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }

  /* ------------------------------------------------------------------ FFT */

  // In-place radix-2 complex FFT. sign = -1 forward, +1 inverse (unscaled).
  function fft1d(re, im, sign) {
    var n = re.length, i, j, k, len;
    for (i = 1, j = 0; i < n; i++) {
      var bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { var t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (len = 2; len <= n; len <<= 1) {
      var ang = sign * 2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (i = 0; i < n; i += len) {
        var cr = 1, ci = 0;
        for (k = 0; k < len / 2; k++) {
          var a = i + k, b = a + len / 2;
          var xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
          var ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
        }
      }
    }
  }
  // 2D FFT on n x n row-major arrays. Inverse is scaled by 1/n^2 (like torch.fft.ifft2).
  function fft2d(re, im, n, inverse) {
    var sign = inverse ? 1 : -1, r = new Float64Array(n), c = new Float64Array(n), x, y;
    for (y = 0; y < n; y++) {
      for (x = 0; x < n; x++) { r[x] = re[y * n + x]; c[x] = im[y * n + x]; }
      fft1d(r, c, sign);
      for (x = 0; x < n; x++) { re[y * n + x] = r[x]; im[y * n + x] = c[x]; }
    }
    for (x = 0; x < n; x++) {
      for (y = 0; y < n; y++) { r[y] = re[y * n + x]; c[y] = im[y * n + x]; }
      fft1d(r, c, sign);
      for (y = 0; y < n; y++) { re[y * n + x] = r[y]; im[y * n + x] = c[y]; }
    }
    if (inverse) { var s = 1 / (n * n); for (var i = 0; i < n * n; i++) { re[i] *= s; im[i] *= s; } }
  }
  // fftshift for even n (it is its own inverse).
  function shift(a, n) {
    var o = new Float64Array(n * n), hn = n / 2;
    for (var y = 0; y < n; y++) for (var x = 0; x < n; x++)
      o[((y + hn) % n) * n + ((x + hn) % n)] = a[y * n + x];
    return o;
  }
  // Real image -> centered spectrum {re, im}.
  function spectrum(img, n) {
    var re = Float64Array.from(img), im = new Float64Array(n * n);
    fft2d(re, im, n, false);
    return { re: shift(re, n), im: shift(im, n) };
  }
  // Centered spectrum -> real part of the image.
  function inverseReal(sp, n) {
    var re = shift(sp.re, n), im = shift(sp.im, n);
    fft2d(re, im, n, true);
    return re;
  }
  // Tree-Ring's circular mask, centered on the zero-frequency value as the paper describes.
  // (The official circle_mask() flips the y axis, which moves its center one row up, to
  // row n/2 - 1. Set TR_DY = -1 to reproduce that; rotated rings then stop lining up.)
  var TR_DY = 0;
  function trMask(n, r) {
    var m = new Uint8Array(n * n), cx = n / 2, cy = n / 2 + TR_DY;
    for (var y = 0; y < n; y++) for (var x = 0; x < n; x++)
      if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r) m[y * n + x] = 1;
    return m;
  }
  function circleMask(n, r) {
    var m = new Uint8Array(n * n), c = n / 2;
    for (var y = 0; y < n; y++) for (var x = 0; x < n; x++)
      if ((x - c) * (x - c) + (y - c) * (y - c) <= r * r) m[y * n + x] = 1;
    return m;
  }

  /* ------------------------------------------------------------- drawing */

  // matplotlib's YlGnBu_r (YlGnBu reversed): low = dark blue, high = pale yellow.
  var YLGNBU = [[8, 29, 88], [37, 52, 148], [34, 94, 168], [29, 145, 192], [65, 182, 196], [127, 205, 187], [199, 233, 180], [237, 248, 177], [255, 255, 217]];
  // v in 0..1 -> [r, g, b]. Low = dark blue, high = pale yellow (colors matched by eye to the paper's figures).
  function mapColor(v) {
    var q = v * (YLGNBU.length - 1), j = Math.min(YLGNBU.length - 2, Math.floor(q)), f = q - j, c0 = YLGNBU[j], c1 = YLGNBU[j + 1];
    return [c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f];
  }
  // Draw a scalar n x n field into a canvas, nearest-neighbor upscaled.
  function drawField(canvas, a, n, lo, hi, opts) {
    opts = opts || {};
    var off = document.createElement("canvas"); off.width = n; off.height = n;
    var ctx = off.getContext("2d"), im = ctx.createImageData(n, n), d = im.data;
    for (var i = 0; i < n * n; i++) {
      var v = clamp((a[i] - lo) / (hi - lo || 1), 0, 1);
      var r, g, b;
      if (opts.ylgnbu) { var col = mapColor(v); r = col[0]; g = col[1]; b = col[2]; }
      else { r = g = b = 255 * v; }
      d[4 * i] = r; d[4 * i + 1] = g; d[4 * i + 2] = b; d[4 * i + 3] = opts.hide && opts.hide[i] ? 0 : opts.fade && opts.fade[i] ? 50 : 255; // hide: fully transparent
    }
    ctx.putImageData(im, 0, 0);
    var c = canvas.getContext("2d");
    c.imageSmoothingEnabled = !!opts.smooth;
    c.clearRect(0, 0, canvas.width, canvas.height);
    c.drawImage(off, 0, 0, canvas.width, canvas.height);
    return c;
  }
  function logMag(sp, n) {
    var o = new Float64Array(n * n);
    for (var i = 0; i < n * n; i++) o[i] = Math.log1p(Math.hypot(sp.re[i], sp.im[i]));
    return o;
  }
  function range(a) {
    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < a.length; i++) { if (a[i] < lo) lo = a[i]; if (a[i] > hi) hi = a[i]; }
    return [lo, hi];
  }
  function circleOverlay(ctx, canvas, n, r, color, dy) {
    var s = canvas.width / n, cy = n / 2 + (dy || 0);
    ctx.save();
    ctx.strokeStyle = color || "#e8590c"; ctx.lineWidth = Math.max(1.5, canvas.width / 220);
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.arc((n / 2 + 0.5) * s, (cy + 0.5) * s, (r + 0.5) * s, 0, 2 * Math.PI); ctx.stroke();
    ctx.restore();
  }
  function canvasEl(px, label, cls) {
    var c = h("canvas", { width: px, height: px, class: "tr-canvas" });
    return { canvas: c, fig: h("figure", { class: "tr-fig " + (cls || "") }, [c, label ? h("figcaption", { text: label }) : null]) };
  }

  /* --------------------------------------------------------- resampling */

  // Bilinear sample of a single-channel n x n field; outside -> fill.
  function sample(a, n, x, y, fill) {
    var x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
    function at(xx, yy) { return xx < 0 || yy < 0 || xx >= n || yy >= n ? fill : a[yy * n + xx]; }
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
  }
  // Rotate by deg around the center (like torchvision, corners filled).
  function rotate(a, n, deg, fill) {
    var o = new Float64Array(n * n), t = -deg * Math.PI / 180, cs = Math.cos(t), sn = Math.sin(t), c = (n - 1) / 2;
    for (var y = 0; y < n; y++) for (var x = 0; x < n; x++) {
      var dx = x - c, dy = y - c;
      o[y * n + x] = sample(a, n, c + cs * dx - sn * dy, c + sn * dx + cs * dy, fill);
    }
    return o;
  }
  // Like torchvision's RandomResizedCrop(scale=(area, area), ratio=(3/4, 3/4)), the paper's
  // crop & scale attack: a 3:4 (width:height) crop covering `area` of the image, at a fixed
  // position (pos = where in the free space it sits), stretched back to n x n.
  var CROP_RATIO = 0.75, CROP_POS = 0.5;
  function cropScale(a, n, area) {
    var hf = Math.min(1, Math.sqrt(area / CROP_RATIO)), wf = hf < 1 ? Math.sqrt(area * CROP_RATIO) : area;
    var cw = wf * n, ch = hf * n, ox = (n - cw) * CROP_POS, oy = (n - ch) * CROP_POS, o = new Float64Array(n * n);
    for (var y = 0; y < n; y++) for (var x = 0; x < n; x++)
      o[y * n + x] = sample(a, n, ox + (x + 0.5) * cw / n - 0.5, oy + (y + 0.5) * ch / n - 0.5, 0);
    return o;
  }
  // Rotate a periodic n x n field about index (0, 0), the origin of the DFT, with wrap-around.
  // This rotates its Fourier map about the zero frequency and adds no phase ramp (bilinear
  // interpolation still costs some accuracy):
  // the "rotation in pixel space = rotation in Fourier space" property the paper relies on.
  function rotatePeriodic(a, n, deg) {
    var o = new Float64Array(n * n), t = -deg * Math.PI / 180, cs = Math.cos(t), sn = Math.sin(t), hn = n / 2;
    function at(xx, yy) { return a[(((yy % n) + n) % n) * n + (((xx % n) + n) % n)]; }
    for (var y = 0; y < n; y++) for (var x = 0; x < n; x++) {
      var dx = ((x + hn) % n) - hn, dy = ((y + hn) % n) - hn;
      var sx = cs * dx - sn * dy, sy = sn * dx + cs * dy, x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
      o[y * n + x] = (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
    }
    return o;
  }
  function gaussKernel(sigma) {
    var r = Math.max(1, Math.ceil(sigma * 3)), k = new Float64Array(2 * r + 1), s = 0;
    for (var i = -r; i <= r; i++) { k[i + r] = Math.exp(-i * i / (2 * sigma * sigma)); s += k[i + r]; }
    for (i = 0; i < k.length; i++) k[i] /= s;
    return k;
  }
  // Separable Gaussian blur with edge clamping.
  function blur(a, w, hgt, sigma) {
    if (sigma < 0.05) return Float64Array.from(a);
    var k = gaussKernel(sigma), r = (k.length - 1) / 2, tmp = new Float64Array(w * hgt), o = new Float64Array(w * hgt), x, y, i, s;
    for (y = 0; y < hgt; y++) for (x = 0; x < w; x++) {
      s = 0; for (i = -r; i <= r; i++) s += k[i + r] * a[y * w + clamp(x + i, 0, w - 1)];
      tmp[y * w + x] = s;
    }
    for (y = 0; y < hgt; y++) for (x = 0; x < w; x++) {
      s = 0; for (i = -r; i <= r; i++) s += k[i + r] * tmp[clamp(y + i, 0, hgt - 1) * w + x];
      o[y * w + x] = s;
    }
    return o;
  }
  function upsample(a, n, f) { // bilinear, n -> n*f
    var m = n * f, o = new Float64Array(m * m);
    for (var y = 0; y < m; y++) for (var x = 0; x < m; x++)
      o[y * m + x] = sample(a, n, clamp((x + 0.5) / f - 0.5, 0, n - 1), clamp((y + 0.5) / f - 0.5, 0, n - 1), 0);
    return o;
  }
  function downsample(a, m, f) { // box average, m -> m/f
    var n = m / f, o = new Float64Array(n * n);
    for (var y = 0; y < m; y++) for (var x = 0; x < m; x++) o[Math.floor(y / f) * n + Math.floor(x / f)] += a[y * m + x];
    for (var i = 0; i < n * n; i++) o[i] /= f * f;
    return o;
  }

  /* ---------------------------------------------------------- JPEG (real) */

  // Encode RGB planes as a real JPEG with the browser's encoder, then decode.
  function jpegRoundTrip(planes, w, hgt, q) {
    var c = document.createElement("canvas"); c.width = w; c.height = hgt;
    var ctx = c.getContext("2d"), im = ctx.createImageData(w, hgt), d = im.data;
    for (var i = 0; i < w * hgt; i++) {
      d[4 * i] = clamp(Math.round(planes[0][i]), 0, 255);
      d[4 * i + 1] = clamp(Math.round(planes[1][i]), 0, 255);
      d[4 * i + 2] = clamp(Math.round(planes[2][i]), 0, 255);
      d[4 * i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    return new Promise(function (resolve) {
      c.toBlob(function (blob) {
        createImageBitmap(blob).then(function (bmp) {
          ctx.clearRect(0, 0, w, hgt); ctx.drawImage(bmp, 0, 0);
          var dd = ctx.getImageData(0, 0, w, hgt).data, out = [new Float64Array(w * hgt), new Float64Array(w * hgt), new Float64Array(w * hgt)];
          for (var j = 0; j < w * hgt; j++) { out[0][j] = dd[4 * j]; out[1][j] = dd[4 * j + 1]; out[2][j] = dd[4 * j + 2]; }
          resolve(out);
        });
      }, "image/jpeg", q / 100);
    });
  }

  /* ------------------------------------------------------- p-value math */

  function logGamma(x) { // Lanczos
    var g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
      -176.61503916999185, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
    x -= 1; var a = c[0], t = x + g + 0.5;
    for (var i = 1; i < 9; i++) a += c[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  // log of the regularised lower incomplete gamma P(a, x).
  function logLowerGamma(a, x) {
    if (x <= 0) return -Infinity;
    var pre = -x + a * Math.log(x) - logGamma(a);
    if (x < a + 1) {
      var term = 1 / a, sum = term;
      for (var n = 1; n < 2000; n++) { term *= x / (a + n); sum += term; if (term < sum * 1e-15) break; }
      return Math.log(sum) + pre;
    }
    var b = x + 1 - a, c = 1e300, d = 1 / b, hh = d; // Lentz continued fraction for Q
    for (var i = 1; i < 2000; i++) {
      var an = -i * (i - a); b += 2;
      d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300;
      c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d; var del = d * c; hh *= del; if (Math.abs(del - 1) < 1e-15) break;
    }
    var q = Math.exp(Math.log(hh) + pre);
    return Math.log(Math.max(1e-300, 1 - q));
  }
  // log CDF of the noncentral chi-square with k dof and noncentrality lam (Poisson mixture).
  function logNcChi2Cdf(x, k, lam) {
    var half = lam / 2, jmax = Math.ceil(half + 30 * Math.sqrt(half + 1) + 50), terms = [], best = -Infinity;
    for (var j = 0; j <= jmax; j++) {
      var lp = half > 0 ? -half + j * Math.log(half) - logGamma(j + 1) : (j === 0 ? 0 : -Infinity);
      var t = lp + logLowerGamma(k / 2 + j, x / 2);
      terms.push(t); if (t > best) best = t;
    }
    if (best === -Infinity) return -Infinity;
    var s = 0; for (j = 0; j < terms.length; j++) s += Math.exp(terms[j] - best);
    return best + Math.log(s);
  }
  function fmtP(logp) {
    var l10 = logp / Math.LN10;
    if (l10 > -3) return document.createTextNode("p = " + Math.exp(logp).toFixed(3));
    var e = Math.max(-300, Math.round(l10));
    var span = h("span", {}, [(l10 < -300 ? "p < 10" : "p ≈ 10"), h("sup", { text: String(e) })]);
    return span;
  }

  /* ----------------------------------------------------------- Tree-Ring */

  var N = 64;                                   // latent side (SD 512 / 8)
  var LATENT_SEED = 2023, KEY_SEED = 7;

  function makeKey(type, r, seed) {
    var sp = spectrum(randn(N * N, seed), N), re = sp.re, im = sp.im;
    if (type === "zeros") return { re: new Float64Array(N * N), im: new Float64Array(N * N) };
    if (type === "rings") {
      var kr = new Float64Array(N * N), ki = new Float64Array(N * N);
      for (var i = r; i >= 1; i--) {               // outermost first, like the official code
        var m = trMask(N, i), vr = re[i], vi = im[i]; // value at row 0, column i
        for (var p = 0; p < N * N; p++) if (m[p]) { kr[p] = vr; ki[p] = vi; }
      }
      return { re: kr, im: ki };
    }
    return { re: re, im: im };                      // rand: random Fourier values
  }
  function embedKey(noise, key, mask) {
    var sp = spectrum(noise, N);
    for (var p = 0; p < N * N; p++) if (mask[p]) { sp.re[p] = key.re[p]; sp.im[p] = key.im[p]; }
    return { spec: sp, noise: inverseReal(sp, N) };
  }
  // Distance and p-value of a recovered noise against the key (paper Sec. 3).
  function detect(noise, key, mask) {
    // As get_p_value() in the official code: sigma is the (unbiased) std of the real and
    // imaginary parts of the recovered values in the mask, taken together.
    var sp = spectrum(noise, N), s1 = 0, s2 = 0, d = 0, eta = 0, lam = 0, m = 0, p;
    for (p = 0; p < N * N; p++) if (mask[p]) { s1 += sp.re[p] + sp.im[p]; s2 += sp.re[p] * sp.re[p] + sp.im[p] * sp.im[p]; m++; }
    var sigma2 = (s2 - s1 * s1 / (2 * m)) / (2 * m - 1); m = 0;
    if (!(sigma2 > 1e-9)) sigma2 = NaN;             // an all-black image: nothing to measure
    for (p = 0; p < N * N; p++) if (mask[p]) {
      var dr = key.re[p] - sp.re[p], di = key.im[p] - sp.im[p];
      d += Math.hypot(dr, di);
      eta += (dr * dr + di * di) / sigma2;
      lam += (key.re[p] * key.re[p] + key.im[p] * key.im[p]) / sigma2;
      m++;
    }
    return { spec: sp, dist: d / m, logp: isNaN(sigma2) ? 0 : logNcChi2Cdf(eta, 2 * m, lam) };
  }

  /* -------------------------------------------------------------- DwtDct */

  var SCALE = 36, BITS = 32;
  var C4 = (function () { // orthonormal 4x4 DCT-II matrix
    var m = [];
    for (var k = 0; k < 4; k++) { m.push([]); for (var n = 0; n < 4; n++) m[k].push((k === 0 ? Math.sqrt(0.25) : Math.sqrt(0.5)) * Math.cos(Math.PI * (2 * n + 1) * k / 8)); }
    return m;
  })();
  function dct4(b, inv) { // b: 16 values row-major; returns new array
    var t = new Float64Array(16), o = new Float64Array(16), i, j, k;
    for (i = 0; i < 4; i++) for (j = 0; j < 4; j++) { var s = 0; for (k = 0; k < 4; k++) s += (inv ? C4[k][i] : C4[i][k]) * b[k * 4 + j]; t[i * 4 + j] = s; }
    for (i = 0; i < 4; i++) for (j = 0; j < 4; j++) { s = 0; for (k = 0; k < 4; k++) s += t[i * 4 + k] * (inv ? C4[k][j] : C4[j][k]); o[i * 4 + j] = s; }
    return o;
  }
  function toYUV(p) { // OpenCV BGR2YUV conventions
    var n = p[0].length, Y = new Float64Array(n), U = new Float64Array(n), V = new Float64Array(n);
    for (var i = 0; i < n; i++) {
      var y = 0.299 * p[0][i] + 0.587 * p[1][i] + 0.114 * p[2][i];
      Y[i] = y; U[i] = 0.492 * (p[2][i] - y) + 128; V[i] = 0.877 * (p[0][i] - y) + 128;
    }
    return [Y, U, V];
  }
  function fromYUV(q) {
    var n = q[0].length, R = new Float64Array(n), G = new Float64Array(n), B = new Float64Array(n);
    for (var i = 0; i < n; i++) {
      var y = q[0][i], b = y + (q[1][i] - 128) / 0.492, r = y + (q[2][i] - 128) / 0.877;
      R[i] = r; B[i] = b; G[i] = (y - 0.299 * r - 0.114 * b) / 0.587;
    }
    return [R, G, B];
  }
  function haar(a, w) { // -> {A,H,V,D} each (w/2)^2 (pywt conventions)
    var m = w / 2, A = new Float64Array(m * m), H = new Float64Array(m * m), V = new Float64Array(m * m), D = new Float64Array(m * m);
    for (var y = 0; y < m; y++) for (var x = 0; x < m; x++) {
      var p = a[2 * y * w + 2 * x], q = a[2 * y * w + 2 * x + 1], r = a[(2 * y + 1) * w + 2 * x], s = a[(2 * y + 1) * w + 2 * x + 1], i = y * m + x;
      A[i] = (p + q + r + s) / 2; H[i] = (p + q - r - s) / 2; V[i] = (p - q + r - s) / 2; D[i] = (p - q - r + s) / 2;
    }
    return { A: A, H: H, V: V, D: D };
  }
  function ihaar(c, w) {
    var m = w / 2, o = new Float64Array(w * w);
    for (var y = 0; y < m; y++) for (var x = 0; x < m; x++) {
      var i = y * m + x, A = c.A[i], H = c.H[i], V = c.V[i], D = c.D[i];
      o[2 * y * w + 2 * x] = (A + H + V + D) / 2; o[2 * y * w + 2 * x + 1] = (A + H - V - D) / 2;
      o[(2 * y + 1) * w + 2 * x] = (A - H + V - D) / 2; o[(2 * y + 1) * w + 2 * x + 1] = (A - H - V + D) / 2;
    }
    return o;
  }
  // Visit every 4x4 block of the approximation band in order; fn(block16, bitIndex) may return a new block.
  function eachBlock(A, m, fn) {
    var num = 0, b = new Float64Array(16);
    for (var by = 0; by < m / 4; by++) for (var bx = 0; bx < m / 4; bx++) {
      for (var i = 0; i < 4; i++) for (var j = 0; j < 4; j++) b[i * 4 + j] = A[(by * 4 + i) * m + bx * 4 + j];
      var nb = fn(dct4(b, false), num % BITS);
      if (nb) { var px = dct4(nb, true); for (i = 0; i < 4; i++) for (j = 0; j < 4; j++) A[(by * 4 + i) * m + bx * 4 + j] = px[i * 4 + j]; }
      num++;
    }
  }
  function maxAC(d) { var pos = 1; for (var i = 2; i < 16; i++) if (Math.abs(d[i]) > Math.abs(d[pos])) pos = i; return pos; }
  function dwtDctEncode(rgb, w, bits) {
    var yuv = toYUV(rgb);
    [1].forEach(function (ch) { // U only, as the library documents
      var c = haar(yuv[ch], w);
      eachBlock(c.A, w / 2, function (d, bi) {
        var pos = maxAC(d), v = d[pos], s = v >= 0 ? 1 : -1;
        d[pos] = s * (Math.floor(Math.abs(v) / SCALE) + 0.25 + 0.5 * bits[bi]) * SCALE;
        return d;
      });
      yuv[ch] = ihaar(c, w);
    });
    var out = fromYUV(yuv);
    out.forEach(function (pl) { for (var i = 0; i < pl.length; i++) pl[i] = clamp(Math.round(pl[i]), 0, 255); });
    return out;
  }
  function dwtDctDecode(rgb, w) {
    var yuv = toYUV(rgb), sum = new Float64Array(BITS), cnt = new Float64Array(BITS);
    [1].forEach(function (ch) { // U only, as the library documents
      var c = haar(yuv[ch], w);
      eachBlock(c.A, w / 2, function (d, bi) {
        sum[bi] += (Math.abs(d[maxAC(d)]) % SCALE) > 0.5 * SCALE ? 1 : 0; cnt[bi]++;
        return null;
      });
    });
    // Each bit is a majority vote over all the blocks that carry it (128 here).
    var out = [], frac = []; for (var i = 0; i < BITS; i++) { frac.push(sum[i] / cnt[i]); out.push(frac[i] > 0.5 ? 1 : 0); }
    out.frac = frac;                                 // share of blocks that voted 1, per bit
    return out;
  }

  /* ------------------------------------------------------- shared image */

  var IMG = 512;
  var photoPromise = null;
  function loadPhoto(src) {
    if (photoPromise) return photoPromise;
    photoPromise = new Promise(function (resolve, reject) {
      var img = new Image();
      img.onload = function () {
        var c = document.createElement("canvas"); c.width = IMG; c.height = IMG;
        var ctx = c.getContext("2d"); ctx.drawImage(img, 0, 0, IMG, IMG);
        var d = ctx.getImageData(0, 0, IMG, IMG).data, p = [new Float64Array(IMG * IMG), new Float64Array(IMG * IMG), new Float64Array(IMG * IMG)];
        for (var i = 0; i < IMG * IMG; i++) { p[0][i] = d[4 * i]; p[1][i] = d[4 * i + 1]; p[2][i] = d[4 * i + 2]; }
        resolve(p);
      };
      img.onerror = reject;
      img.src = src;
    });
    return photoPromise;
  }
  function luminance(p) {
    var n = p[0].length, o = new Float64Array(n);
    for (var i = 0; i < n; i++) o[i] = 0.299 * p[0][i] + 0.587 * p[1][i] + 0.114 * p[2][i];
    return o;
  }
  function drawRGB(canvas, p, w) {
    var off = document.createElement("canvas"); off.width = w; off.height = w;
    var ctx = off.getContext("2d"), im = ctx.createImageData(w, w), d = im.data;
    for (var i = 0; i < w * w; i++) { d[4 * i] = p[0][i]; d[4 * i + 1] = p[1][i]; d[4 * i + 2] = p[2][i]; d[4 * i + 3] = 255; }
    ctx.putImageData(im, 0, 0);
    var c = canvas.getContext("2d"); c.imageSmoothingEnabled = true; c.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  // A range input drawn as one neuron riding its edge: the thumb is the neuron, and the edge is
  // solid up to it (--p = position from 0 to 1). It stays a native input for keyboard and screen readers.
  function slider(label, min, max, step, value, fmt) {
    var input = h("input", { type: "range", min: min, max: max, step: step, value: value });
    var track = h("span", { class: "tr-neuron-track" }, [input]);
    var out = h("output", { class: "tr-val" });
    var wrap = h("label", { class: "tr-slider" }, [h("span", { class: "tr-slider-label", text: label }), track, out]);
    function frac(v) { var lo = +input.min, hi = +input.max; return hi > lo ? (v - lo) / (hi - lo) : 0; }
    function show() { out.textContent = fmt ? fmt(+input.value) : input.value; track.style.setProperty("--p", frac(+input.value).toFixed(4)); }
    input.addEventListener("input", show); show();
    return { el: wrap, input: input, track: track, frac: frac, set: function (v) { input.value = v; show(); }, get: function () { return +input.value; }, label: wrap.firstChild };
  }
  function chips(options, value, onChange) {
    var row = h("div", { class: "tr-chips", role: "radiogroup" }), btns = {};
    options.forEach(function (o) {
      var b = h("button", { type: "button", class: "tr-chip", role: "radio", text: o.label });
      b.addEventListener("click", function () { set(o.value); onChange(o.value); });
      btns[o.value] = b; row.appendChild(b);
    });
    function set(v) { for (var k in btns) { btns[k].classList.toggle("on", k === v); btns[k].setAttribute("aria-checked", k === v ? "true" : "false"); } }
    set(value);
    return { el: row, set: set };
  }
  // Coalesce rapid slider events into one render per frame; async renders drop stale results.
  function scheduler(fn) {
    var pending = false, token = 0;
    return function () {
      if (pending) return; pending = true;
      requestAnimationFrame(function () { pending = false; token++; fn(token, function () { return token; }); });
    };
  }

  /* ======================================= widget: how the map is made */

  // One point of the Fourier map at a time: multiply the image by one stripe pattern and add up
  // every pixel. The image is the full square, so its mismatched top and bottom edges put a
  // vertical streak on the map (the post explains it).
  function widgetHow(root) {
    var n = 128, hn = n / 2, src = root.getAttribute("data-photo"), kx = 5, ky = -3;
    var p1 = canvasEl(256, "1 · image"), p2 = canvasEl(256, "2 · stripes"),
        p3 = canvasEl(256, "3 · multiplied"), p4 = canvasEl(256, "4 · Fourier map");
    [p1, p2, p3].forEach(function (p) { p.canvas.classList.add("tr-smooth"); });
    p4.canvas.classList.add("tr-pick");
    var freq = slider("stripes", 0, 60, 1, 6);
    var dir = slider("direction", 0, 359, 1, 31, function (v) { return v + "°"; });
    var num = h("strong", { class: "tr-mono" }), swatch = h("span", { class: "tr-swatch" });
    var playIcon = h("span", { class: "tr-link-icon", "aria-hidden": "true", text: "▶" }), playText = document.createTextNode("build the map");
    var play = h("button", { type: "button", class: "tr-link tr-play" }, [playIcon, playText]);
    var stats = h("p", { class: "tr-stats" }, ["Sum of panel 3: ", num, ", shown on the map as ", swatch]);
    var progress = h("p", { class: "tr-stats", hidden: "" });
    root.appendChild(h("div", { class: "tr-play-row" }, [play]));
    root.appendChild(h("div", { class: "tr-row tr-four" }, [p1.fig, p2.fig, p3.fig, p4.fig]));
    root.appendChild(h("div", { class: "tr-form tr-form-even" }, [freq.el, dir.el]));
    root.appendChild(stats); root.appendChild(progress);
    var lum = null, sp = null, mag = null, lo = 0, hi = 1;
    var hidden = null; // while the build animation runs: 1 = map point not measured yet
    var showStreak = false; // set while the reader hovers "bright vertical streak" in the text
    function draw() {
      if (!lum) return;
      var idx = (ky + hn) * n + (kx + hn);
      // The transform measures each pattern at two positions a quarter stripe apart and combines
      // them. That equals sliding the stripes to where they fit the image best (the phase).
      var phase = Math.atan2(sp.im[idx], sp.re[idx]), st = new Float64Array(n * n), prod = new Float64Array(n * n), sum = 0;
      for (var y = 0; y < n; y++) for (var x = 0; x < n; x++) {
        var p = y * n + x;
        st[p] = Math.cos(2 * Math.PI * (kx * x + ky * y) / n + phase);
        prod[p] = lum[p] * st[p]; sum += prod[p];
      }
      drawField(p2.canvas, st, n, -1, 1, { smooth: true });
      drawField(p3.canvas, prod, n, -255, 255, { smooth: true }); // mid-gray = 0
      var ctx = drawField(p4.canvas, mag, n, lo, hi, { ylgnbu: true, hide: hidden });
      if (showStreak) highlightStreak(ctx, p4.canvas.width / n);
      // Marker: a line from the center (0 stripes) to the chosen point, and a ring around it.
      var s = p4.canvas.width / n, cx = (hn + 0.5) * s, px = (kx + hn + 0.5) * s, py = (ky + hn + 0.5) * s;
      ctx.save();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "rgba(0, 0, 0, 0.55)"; ctx.beginPath(); ctx.arc(px, py, 8.5, 0, 2 * Math.PI); ctx.stroke();
      ctx.strokeStyle = "#e8590c";
      ctx.beginPath(); ctx.moveTo(cx, cx); ctx.lineTo(px, py); ctx.stroke();
      ctx.beginPath(); ctx.arc(px, py, 7, 0, 2 * Math.PI); ctx.stroke();
      ctx.restore();
      num.textContent = Math.round(sum).toLocaleString("en-US");
      var col = mapColor(clamp((mag[idx] - lo) / (hi - lo || 1), 0, 1));
      swatch.style.backgroundColor = "rgb(" + Math.round(col[0]) + "," + Math.round(col[1]) + "," + Math.round(col[2]) + ")";
    }
    /* The build animation: measure every pattern in turn, from the center outward, and color in
       its point. Slow at first, so the first stripe patterns can be seen, then faster and faster. */
    var order = null, anim = 0, saved = null, DURATION = 10000;
    function buildOrder() {
      order = [];
      for (var y = -hn; y < hn; y++) for (var x = -hn; x < hn; x++) order.push([x, y]);
      order.sort(function (a, b) { return (Math.hypot(a[0], a[1]) - Math.hypot(b[0], b[1])) || (Math.atan2(a[1], a[0]) - Math.atan2(b[1], b[0])); });
    }
    function startBuild() {
      if (!lum) return;
      stopBuild();
      if (!order) buildOrder();
      saved = [kx, ky]; hidden = new Uint8Array(n * n).fill(1);
      stats.hidden = true; progress.hidden = false;
      playIcon.textContent = "■"; playText.textContent = "stop";
      var t0 = performance.now(), shown = 0;
      (function frame(now) {
        var u = Math.min(1, (now - t0) / DURATION), target = Math.max(1, Math.round(order.length * Math.pow(u, 4)));
        for (; shown < target; shown++) { var k = order[shown]; hidden[(k[1] + hn) * n + (k[0] + hn)] = 0; }
        kx = order[shown - 1][0]; ky = order[shown - 1][1];
        progress.textContent = "Measuring pattern " + shown.toLocaleString("en-US") + " of " + order.length.toLocaleString("en-US") + ": " +
          Math.hypot(kx, ky).toFixed(0) + " stripes, " + ((Math.round(Math.atan2(-ky, kx) * 180 / Math.PI) + 360) % 360) + "°.";
        draw();
        if (u < 1) anim = requestAnimationFrame(frame); else finishBuild(true);
      })(t0);
    }
    function stopBuild() { if (anim) { cancelAnimationFrame(anim); anim = 0; finishBuild(true); } } // back to the sliders' pattern
    function finishBuild(restore) {
      anim = 0; hidden = null;
      if (restore && saved) { kx = saved[0]; ky = saved[1]; }
      saved = null;
      stats.hidden = false; progress.hidden = true;
      playIcon.textContent = "↻"; playText.textContent = "build again";
      draw();
    }
    play.addEventListener("click", function () { if (anim) stopBuild(); else startBuild(); });

    // The vertical streak is the column of patterns with horizontal stripes (kx = 0). Dim the rest
    // of the map and outline that column.
    function highlightStreak(ctx, s) {
      var x0 = (hn - 1) * s, w = 3 * s;
      ctx.save();
      ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
      ctx.fillRect(0, 0, x0, ctx.canvas.height); ctx.fillRect(x0 + w, 0, ctx.canvas.width - x0 - w, ctx.canvas.height);
      ctx.strokeStyle = "#e8590c"; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
      ctx.strokeRect(x0 - 1, 1, w + 2, ctx.canvas.height - 2);
      ctx.restore();
    }
    // Text in the post can point at the streak: <span class="tr-hint" data-hint="streak">.
    // Hover or keyboard focus shows it; a tap toggles it on touch screens.
    document.querySelectorAll('.tr-hint[data-hint="streak"]').forEach(function (el) {
      el.setAttribute("tabindex", "0");
      function set(v) { showStreak = v; el.classList.toggle("tr-hint-on", v); draw(); }
      el.addEventListener("mouseenter", function () { set(true); });
      el.addEventListener("mouseleave", function () { set(false); });
      el.addEventListener("focus", function () { set(true); });
      el.addEventListener("blur", function () { set(false); });
      el.addEventListener("click", function () { set(!showStreak); });
    });

    function fromSliders() {
      if (anim) { cancelAnimationFrame(anim); finishBuild(false); }
      var f = freq.get(), t = dir.get() * Math.PI / 180;
      kx = Math.round(f * Math.cos(t)); ky = Math.round(-f * Math.sin(t)); // screen y points down
      draw();
    }
    function pick(e) {
      if (anim) { cancelAnimationFrame(anim); finishBuild(false); }
      var r = p4.canvas.getBoundingClientRect();
      kx = clamp(Math.floor((e.clientX - r.left) / r.width * n) - hn, 1 - hn, hn - 1);
      ky = clamp(Math.floor((e.clientY - r.top) / r.height * n) - hn, 1 - hn, hn - 1);
      freq.set(Math.round(Math.hypot(kx, ky)));
      if (kx || ky) dir.set((Math.round(Math.atan2(-ky, kx) * 180 / Math.PI) + 360) % 360);
      draw();
    }
    freq.input.addEventListener("input", fromSliders); dir.input.addEventListener("input", fromSliders);
    p4.canvas.addEventListener("click", pick);
    p4.canvas.addEventListener("pointermove", function (e) { if (e.pointerType === "mouse" && (e.buttons & 1)) pick(e); });
    loadPhoto(src).then(function (p) {
      var planes = p.map(function (pl) { return downsample(pl, IMG, IMG / n); });
      lum = luminance(planes); sp = spectrum(lum, n); mag = logMag(sp, n);
      // Same color range as the next widget, so the two maps can be compared.
      var rg = range(mag); lo = rg[0] + 0.25 * (rg[1] - rg[0]); hi = rg[1];
      drawRGB(p1.canvas, planes, n);
      draw();
      // Play the build once, the first time the figure is mostly on screen (not with reduced motion).
      if (window.IntersectionObserver && !(window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches)) {
        var io = new IntersectionObserver(function (es) {
          if (es.some(function (e) { return e.isIntersecting; })) { io.disconnect(); startBuild(); }
        }, { threshold: 0.6 });
        io.observe(root);
      }
    });
  }

  /* ===================================================== widget: basics */

  function widgetBasics(root) {
    // 256 x 256: the image is shown large here, and 128 looked blurry. (512 is too slow to drag.)
    var n = 256, hn = n / 2, src = root.getAttribute("data-photo");
    var a = canvasEl(n, "image"), b = canvasEl(n, "Fourier map (log magnitude)");
    a.canvas.classList.add("tr-smooth"); b.canvas.classList.add("tr-see-through");
    var rot = slider("rotate", 0, 180, 1, 0, function (v) { return v + "°"; });
    var rad = slider("circle radius", 1, hn, 1, hn, function (v) { return v >= hn ? "all" : v; });
    var mode = "low";
    var modeChips = chips([{ value: "low", label: "inside" }, { value: "high", label: "outside" }], mode, function (v) { mode = v; draw(); });
    modeChips.el.classList.add("tr-seg");
    modeChips.el.children[0].title = "low-pass filter"; modeChips.el.children[1].title = "high-pass filter";
    root.appendChild(h("div", { class: "tr-row tr-two" }, [a.fig, b.fig]));
    // Controls sit under the panel they act on: rotation under the image, the filter under the map.
    root.appendChild(h("div", { class: "tr-row tr-two tr-paired" }, [
      h("div", { class: "tr-group" }, [rot.el]),
      h("div", { class: "tr-group" }, [rad.el, h("div", { class: "tr-seg-row" }, [h("span", { class: "tr-slider-label", text: "keep" }), modeChips.el, h("span", { class: "tr-slider-label", text: "the circle" })])])
    ]));
    var base = null; // three color planes (R, G, B), n x n each
    var cache = { deg: -1 }; // work that depends only on the angle, reused while the circle changes
    function draw() {
      if (!base) return;
      var deg = rot.get(), r = rad.get();
      if (cache.deg !== deg) {
        var turned = base.map(function (pl) { return rotate(pl, n, deg, 0); });
        // The map shows the brightness channel; the same circle filters each color channel.
        cache = { deg: deg, planes: turned, mag: logMag(spectrum(luminance(turned), n), n), spec: null };
      }
      var planes = cache.planes, mag = cache.mag, rg = range(mag), removed = null;
      if (r < hn) {
        if (!cache.spec) cache.spec = planes.map(function (pl) { return spectrum(pl, n); });
        var m = circleMask(n, r); removed = new Uint8Array(n * n);
        for (var p = 0; p < n * n; p++) removed[p] = (mode === "low") !== !!m[p] ? 1 : 0;
        planes = cache.spec.map(function (f0) {
          var f = { re: Float64Array.from(f0.re), im: Float64Array.from(f0.im) };
          for (var q = 0; q < n * n; q++) if (removed[q]) { f.re[q] = 0; f.im[q] = 0; }
          var o = inverseReal(f, n);
          if (mode === "high") for (q = 0; q < n * n; q++) o[q] += 128; // center removed: show around mid-gray
          return o;
        });
      }
      drawRGB(a.canvas, planes, n);
      // The removed frequencies are faded out on the map.
      var ctx = drawField(b.canvas, mag, n, rg[0] + 0.25 * (rg[1] - rg[0]), rg[1], { ylgnbu: true, fade: removed });
      if (r < hn) circleOverlay(ctx, b.canvas, n, r);
    }
    var schedule = scheduler(draw); // at most one redraw per frame while dragging
    [rot, rad].forEach(function (s) { s.input.addEventListener("input", schedule); });
    loadPhoto(src).then(function (p) {
      // The plain square image, downscaled to n. Rotating it leaves black corners.
      base = p.map(function (pl) { return downsample(pl, IMG, IMG / n); });
      draw();
    });
  }

  /* ====================================================== widget: embed */

  function widgetEmbed(root) {
    var type = "rings", r = 10, keySeed = KEY_SEED, noise = randn(N * N, LATENT_SEED);
    var p1 = canvasEl(220, "1 · starting noise"), p2 = canvasEl(220, "2 · Fourier map"),
        p3 = canvasEl(220, "3 · key written in the circle"), p4 = canvasEl(220, "4 · watermarked noise (inverse FFT)");
    var typeChips = chips([{ value: "rings", label: "Rings" }, { value: "rand", label: "Rand" }, { value: "zeros", label: "Zeros" }], type, function (v) { type = v; draw(); });
    var rad = slider("circle radius r", 3, 16, 1, r, function (v) { return v + " · " + countMask(v) + " values"; });
    var reseed = h("button", { type: "button", class: "tr-link", title: "draw a different random key" }, [h("span", { class: "tr-link-icon", "aria-hidden": "true", text: "↻" }), "new key"]);
    var stats = h("p", { class: "tr-stats" });
    root.appendChild(h("div", { class: "tr-row tr-four" }, [p1.fig, p2.fig, p3.fig, p4.fig]));
    typeChips.el.classList.add("tr-seg");
    // Two labeled rows: what goes in the circle (the key), and how big the circle is.
    root.appendChild(h("div", { class: "tr-form" }, [
      h("div", { class: "tr-form-row" }, [h("span", { class: "tr-slider-label", text: "key" }), typeChips.el, reseed]),
      rad.el
    ]));
    root.appendChild(stats);
    function countMask(rr) { var m = trMask(N, rr), c = 0; for (var i = 0; i < m.length; i++) c += m[i]; return c; }
    function std(a) { var s = 0, q = 0; for (var i = 0; i < a.length; i++) { s += a[i]; q += a[i] * a[i]; } s /= a.length; return Math.sqrt(q / a.length - s * s); }
    function circleEnergy(s, m) { var e = 0; for (var p = 0; p < N * N; p++) if (m[p]) e += s.re[p] * s.re[p] + s.im[p] * s.im[p]; return e; }
    function draw() {
      r = rad.get();
      var mask = trMask(N, r), key = makeKey(type, r, keySeed), w = embedKey(noise, key, mask);
      var sp = spectrum(noise, N), m0 = logMag(sp, N), m1 = logMag(w.spec, N), rg = range(m0);
      drawField(p1.canvas, noise, N, -3, 3, { ylgnbu: true });
      var c2 = drawField(p2.canvas, m0, N, rg[0], rg[1] + 0.5, { ylgnbu: true }); circleOverlay(c2, p2.canvas, N, r, null, TR_DY);
      var c3 = drawField(p3.canvas, m1, N, rg[0], rg[1] + 0.5, { ylgnbu: true }); circleOverlay(c3, p3.canvas, N, r, null, TR_DY);
      drawField(p4.canvas, w.noise, N, -3, 3, { ylgnbu: true });
      // Energy in the circle after embedding, relative to the noise it replaced. Rings loses its
      // imaginary part on the way back to real noise, so it keeps only part of it.
      var kept = Math.round(100 * circleEnergy(spectrum(w.noise, N), mask) / circleEnergy(sp, mask));
      stats.textContent = "Standard deviation of the noise: " + std(noise).toFixed(3) + " before, " + std(w.noise).toFixed(3) + " after. " +
        (type === "zeros" ? "Zeros removes all the energy in the circle, so the noise drifts away from a normal Gaussian sample."
          : type === "rand" ? "Rand swaps in values of the same kind, so the model sees what looks like ordinary noise."
          : "Rings keeps only the real part of each ring value, so the circle now holds " + kept + "% of the energy it had.");
    }
    rad.input.addEventListener("input", draw);
    reseed.addEventListener("click", function () { keySeed = (keySeed * 7919 + 13) % 100000; draw(); });
    draw();
  }

  /* ================================================= widget: attack lab */

  var ATTACKS = {
    rotation: { label: "Rotation", min: 0, max: 180, step: 1, value: 0, none: 0, paper: 75, unit: function (v) { return v + "°"; },
      fourier: "Rotating an image rotates its Fourier map by the same angle. Rings look the same at every angle; a random pattern does not." },
    jpeg: { label: "JPEG", min: 0, max: 95, step: 1, value: 0, none: 0, paper: 75, unit: function (v) { return v === 0 ? "none" : "quality " + (100 - v); },
      fourier: "JPEG throws away fine detail first, which lives in the outer part of the Fourier map. The key sits at the center." },
    crop: { label: "Crop & scale", min: 0, max: 0.7, step: 0.01, value: 0, none: 0, paper: 0.25, unit: function (v) { return v === 0 ? "none" : "keep " + Math.round((1 - v) * 100) + "%" + (v >= 0.25 ? " (3:4 crop)" : ""); }, // milder crops keep the full height, so they are not 3:4
      fourier: "Cropping and stretching back zooms the image in. That squeezes the Fourier map toward the center, and it also slides the content sideways, which changes the phase of every Fourier value. Together they break the match with the key at stronger crops. DwtDct's block grid stops lining up after a few percent." },
    blur: { label: "Blur", min: 0, max: 8, step: 0.25, value: 0, none: 0, paper: 4, unit: function (v) { return "radius " + v + " px"; },
      fourier: "Blur fades the outer, high-frequency part of the map. The low-frequency center, where the key lives, is barely touched." },
    noise: { label: "Noise", min: 0, max: 0.4, step: 0.01, value: 0, none: 0, paper: 0.1, unit: function (v) { return "σ = " + v.toFixed(2); },
      fourier: "Pixel noise spreads evenly over every frequency, so it only adds a little error to each key value." },
    bright: { label: "Brightness", min: 0, max: 7, step: 0.05, value: 1, none: 1, paper: 6, unit: function (v) { return "×" + v.toFixed(2); },
      fourier: "Brightness multiplies every pixel, so every Fourier value is scaled by the same factor. The rings keep their shape, but the detector compares them with a key of fixed size, so the match weakens steadily as the factor grows. DwtDct's bits live in exact value slots, which scaling (and clipping at white) moves." }
  };

  function widgetAttackLab(root) {
    var src = root.getAttribute("data-photo"), attack = "rotation", keyType = "rings", R = 10;
    var mask = trMask(N, R), noise = randn(N * N, LATENT_SEED);
    var keys = { rings: makeKey("rings", R, KEY_SEED), rand: makeKey("rand", R, KEY_SEED) };
    var wm = { rings: embedKey(noise, keys.rings, mask).noise, rand: embedKey(noise, keys.rand, mask).noise };
    // The hidden message: 4 ASCII characters = 32 bits, 8 per character, most significant bit first.
    var MESSAGE = "Baku";
    var bits = (function () { var b = []; for (var c = 0; c < 4; c++) for (var k = 7; k >= 0; k--) b.push((MESSAGE.charCodeAt(c) >> k) & 1); return b; })();
    function asText(bs) { // 32 bits -> 4 characters; anything outside printable ASCII shows as "·"
      var t = ""; for (var c = 0; c < 4; c++) { var v = 0; for (var k = 0; k < 8; k++) v = 2 * v + bs[8 * c + k]; t += v >= 32 && v <= 126 ? String.fromCharCode(v) : "·"; }
      return t;
    }
    var pixNoise = [randn(IMG * IMG, 11), randn(IMG * IMG, 12), randn(IMG * IMG, 13)];
    var latPix = randn(IMG * IMG, 14);
    var photo = null, marked = null;

    // Controls
    var attackChips = chips(Object.keys(ATTACKS).map(function (k) { return { value: k, label: ATTACKS[k].label }; }), attack, function (v) { attack = v; resetSlider(); run(); });
    attackChips.el.classList.add("tr-seg", "tr-seg-wrap"); // plain words, like the other toggles
    var strength = slider("strength", 0, 1, 0.01, 0, null);
    var paperTick = h("span", { class: "tr-paper-tick", "aria-hidden": "true" }); // the paper's strength, on the edge
    strength.track.appendChild(paperTick);
    var keyChips = chips([{ value: "rings", label: "Rings" }, { value: "rand", label: "Rand" }], keyType, function (v) { keyType = v; run(); });
    keyChips.el.classList.add("tr-seg"); // lives in the Tree-Ring card: it only changes that side
    var caption = h("p", { class: "tr-caption" });

    // Panels
    var img = canvasEl(300, "attacked image (what DwtDct has to read)");
    var lat = canvasEl(150, "attacked noise"), spec = canvasEl(150, "Fourier map");
    var zKey = canvasEl(96, "key", "tr-small"), zRec = canvasEl(96, "attacked", "tr-small"), zDiff = canvasEl(96, "difference", "tr-small");
    [zKey, zRec, zDiff].forEach(function (z) { z.canvas.classList.add("tr-see-through"); });
    var trMetrics = h("div", { class: "tr-metrics" }), dwMetrics = h("div", { class: "tr-metrics" });
    var grid = h("div", { class: "tr-bits" });
    var readText = h("strong", { class: "tr-mono" });
    var cells = []; for (var i = 0; i < BITS; i++) { var c = h("span", { class: "tr-bit" }); cells.push(c); grid.appendChild(c); }

    var trCard = h("section", { class: "tr-card" }, [
      h("h4", { text: "Tree-Ring (key in Fourier space)" }),
      h("div", { class: "tr-seg-row tr-card-pick" }, [h("span", { class: "tr-slider-label", text: "key" }), keyChips.el]),
      h("div", { class: "tr-row tr-two" }, [lat.fig, spec.fig]),
      h("p", { class: "tr-sub tr-line", text: "inside the circle, zoomed in" }),
      h("div", { class: "tr-row tr-three" }, [zKey.fig, zRec.fig, zDiff.fig]),
      trMetrics
    ]);
    var dwCard = h("section", { class: "tr-card" }, [
      h("h4", { text: "DwtDct (bits in pixel blocks)" }),
      (img.fig.classList.add("tr-photo"), img.fig),
      h("p", { class: "tr-sub tr-line" }, ["hidden ", h("strong", { class: "tr-mono", text: "\"" + MESSAGE + "\"" }), " → reads ", readText]),
      grid,
      dwMetrics
    ]);
    root.appendChild(h("div", { class: "tr-controls" }, [attackChips.el, h("div", { class: "tr-strength" }, [strength.el])]));
    root.appendChild(caption);
    root.appendChild(h("div", { class: "tr-row tr-lab" }, [trCard, dwCard]));

    function resetSlider() {
      var A = ATTACKS[attack];
      strength.input.min = A.min; strength.input.max = A.max; strength.input.step = A.step;
      strength.set(A.value);
      strength.label.textContent = A.label;
      // Mark the paper's strength on the edge. For brightness the benchmark draws a random factor,
      // so the mark is the factor of the paper's Figure 3 example (6).
      var pv = A.paper;
      paperTick.hidden = typeof pv === "function";
      if (!paperTick.hidden) strength.track.style.setProperty("--paper", strength.frac(pv).toFixed(4));
      caption.textContent = A.fourier;
      strength.input.dispatchEvent(new Event("input"));
    }
    function fmtStrength() { return ATTACKS[attack].unit(strength.get()); }
    strength.input.addEventListener("input", function () { strength.el.querySelector("output").textContent = fmtStrength(); run(); });

    // Attacks on the 64x64 noise (simulated recovery).
    function attackNoise(x, s) {
      if (s === ATTACKS[attack].none) return Promise.resolve(x); // slider at "no attack"
      var F = 8, m = N * F;
      switch (attack) {
        case "rotation": return Promise.resolve(rotatePeriodic(x, N, s));
        case "crop": return Promise.resolve(cropScale(x, N, 1 - s));
        case "blur": return Promise.resolve(downsample(blur(upsample(x, N, F), m, m, s), m, F));
        case "noise": {
          var up = upsample(x, N, F); // the noise image is shown as v = 0.5 + x/6 in [0, 1]
          for (var i = 0; i < m * m; i++) up[i] += 6 * s * latPix[i];
          return Promise.resolve(downsample(up, m, F));
        }
        case "bright": { // ColorJitter multiplies pixels by s; modeled as scaling the recovered noise,
          // so every Fourier value scales by s. (How far the real pipeline also moves the
          // zero-frequency value depends on the VAE, so that part is left out.)
          var o = new Float64Array(x.length); for (var j = 0; j < o.length; j++) o[j] = s * x[j];
          return Promise.resolve(o);
        }
        case "jpeg": {
          var u = upsample(x, N, F), g = new Float64Array(m * m);
          for (var k = 0; k < m * m; k++) g[k] = clamp(128 + 255 * u[k] / 6, 0, 255);
          return jpegRoundTrip([g, g, g], m, m, 100 - s).then(function (pl) {
            var back = new Float64Array(m * m); for (var q = 0; q < m * m; q++) back[q] = (pl[1][q] - 128) * 6 / 255;
            return downsample(back, m, F);
          });
        }
      }
    }
    // The same attack on the RGB photo.
    function attackImage(p, s) {
      if (s === ATTACKS[attack].none) return Promise.resolve(p); // slider at "no attack"
      function each(fn) { return p.map(fn); }
      switch (attack) {
        case "rotation": return Promise.resolve(each(function (pl) { return rotate(pl, IMG, s, 0); }));
        case "crop": return Promise.resolve(each(function (pl) { return cropScale(pl, IMG, 1 - s); }));
        case "blur": return Promise.resolve(each(function (pl) { return blur(pl, IMG, IMG, s); }));
        case "noise": return Promise.resolve(p.map(function (pl, ci) { var o = new Float64Array(pl.length); for (var i = 0; i < pl.length; i++) o[i] = clamp(pl[i] + 255 * s * pixNoise[ci][i], 0, 255); return o; }));
        case "bright": return Promise.resolve(each(function (pl) { var o = new Float64Array(pl.length); for (var i = 0; i < pl.length; i++) o[i] = clamp(pl[i] * s, 0, 255); return o; }));
        case "jpeg": return jpegRoundTrip(p, IMG, IMG, 100 - s);
      }
    }
    function zoom(canvas, sp, rr) {
      var w = 2 * rr + 3, c0 = N / 2 - rr - 1, r0 = c0 + TR_DY, z = new Float64Array(w * w);
      for (var y = 0; y < w; y++) for (var x = 0; x < w; x++) {
        var p = (r0 + y) * N + (c0 + x); z[y * w + x] = mask[p] ? sp(p) : NaN;
      }
      var off = new Float64Array(w * w), out = new Uint8Array(w * w), lo = Infinity, hi = -Infinity;
      for (var i = 0; i < w * w; i++) { out[i] = isNaN(z[i]) ? 1 : 0; off[i] = out[i] ? 0 : z[i]; if (!out[i]) { lo = Math.min(lo, z[i]); hi = Math.max(hi, z[i]); } }
      return { w: w, a: off, out: out, lo: lo, hi: hi }; // out: pixels outside the circle (drawn transparent)
    }

    var schedule = scheduler(function (token, current) {
      var s = strength.get(), key = keys[keyType], done = 0;
      root.dataset.busy = "1";
      function finished() { if (++done === 2 && token === current()) delete root.dataset.busy; }
      // Tree-Ring
      attackNoise(wm[keyType], s).then(function (x) {
        if (token !== current()) return;
        var det = detect(x, key, mask), mag = logMag(det.spec, N), rg = range(logMag(spectrum(noise, N), N));
        drawField(lat.canvas, x, N, -3, 3, { ylgnbu: true });
        var cx = drawField(spec.canvas, mag, N, rg[0], rg[1] + 0.5, { ylgnbu: true }); circleOverlay(cx, spec.canvas, N, R, null, TR_DY);
        var kz = zoom(null, function (p) { return Math.hypot(key.re[p], key.im[p]); }, R);
        var rz = zoom(null, function (p) { return Math.hypot(det.spec.re[p], det.spec.im[p]); }, R);
        var dz = zoom(null, function (p) { return Math.hypot(key.re[p] - det.spec.re[p], key.im[p] - det.spec.im[p]); }, R);
        // One fixed color scale, set by the key alone, so the key always looks the same and
        // recovered values that grow past it (e.g. brighter images) show up saturated.
        var hi = kz.hi;
        // Only the circle is drawn, with no square behind it, as in the paper's figures.
        drawField(zKey.canvas, kz.a, kz.w, 0, hi, { ylgnbu: true, hide: kz.out });
        drawField(zRec.canvas, rz.a, rz.w, 0, hi, { ylgnbu: true, hide: rz.out });
        drawField(zDiff.canvas, dz.a, dz.w, 0, hi, { ylgnbu: true, hide: dz.out });
        var ok = det.logp < Math.log(0.01);
        trMetrics.replaceChildren(
          h("span", { class: "tr-metric" }, [fmtP(det.logp)]),
          h("span", { class: "tr-verdict " + (ok ? "yes" : "no"), text: ok ? "watermark found" : "watermark lost" }));
        finished();
      });
      // DwtDct
      if (!marked) { done++; return; }
      attackImage(marked, s).then(function (p) {
        if (token !== current()) return;
        drawRGB(img.canvas, p, IMG);
        var got = dwtDctDecode(p, IMG), right = 0;
        readText.textContent = "\"" + asText(got) + "\"";
        for (var i = 0; i < BITS; i++) {
          var good = got[i] === bits[i], a = bits[i] ? got.frac[i] : 1 - got.frac[i]; // share of votes for the true bit
          right += good;
          cells[i].className = "tr-bit " + (good ? "ok" : "bad");
          cells[i].textContent = got[i];
          cells[i].style.setProperty("--v", Math.abs(2 * a - 1).toFixed(3)); // 1 = unanimous, 0 = 50/50
          cells[i].title = Math.round(100 * a) + "% of blocks voted for the hidden bit";
        }
        // 24 of 32 would be ~0.35% likely if wrong bits were random coin flips. They aren't: a
        // broken DwtDct reads (almost) all 0s or all 1s, which scores 17 or 15 on "Baku".
        var ok = right >= 24;
        dwMetrics.replaceChildren(
          h("span", { class: "tr-metric", text: right + "/32 bits" }),
          h("span", { class: "tr-verdict " + (ok ? "yes" : "no"), text: ok ? "watermark found" : "watermark lost" }));
        finished();
      });
    });
    function run() { schedule(); }

    resetSlider();
    loadPhoto(src).then(function (p) {
      photo = p; marked = dwtDctEncode(p, IMG, bits); run();
      // Baselines quoted in the post, under the lab (re-check them if the photo, message or seeds change):
      // unwatermarked noise (seed 99) scores p = 0.662 against the Rings key, and DwtDct reads the
      // unwatermarked photo as all 0s, which matches 17 of the 32 bits of "Baku".
    });
  }

  /* ================================= the paper's pipeline figure, step by step */

  // The figure is a plain <img>, so it shows in full without JavaScript. Here it is replaced by an
  // emptied copy (boxes and titles only, data-blank) with one copy of the full figure per step on
  // top, each clipped to the part that step adds. Coordinates are in a 1400 x 795.6 space.
  var PIPE_W = 1400, PIPE_H = 1400 * 1564 / 2752;
  var PIPE_STEPS = [
    { text: "Start from random noise.", at: [[30, 85], [281, 85], [281, 335], [30, 335]] },
    { text: "Take its Fourier transform and write the key into the center.", at: [[281, 70], [612, 70], [612, 348], [600, 348], [600, 467], [240, 467], [240, 356], [281, 356]] },
    { text: "Transform back: this is the watermarked noise.", at: [[612, 95], [958, 95], [958, 335], [612, 335]] },
    { text: "Generate the image from it, as usual.", at: [[958, 95], [1340, 95], [1340, 328], [958, 328]] },
    { text: "The image gets edited or attacked.", at: [[1185, 328], [1240, 328], [1240, 500], [1330, 500], [1330, 755], [1103, 755], [1103, 500], [1185, 500]] },
    { text: "Run the model backwards and take the Fourier transform: the rings are still there.", at: [[604, 515], [1102, 515], [1102, 755], [636, 755], [636, 556], [604, 556]] },
    { text: "Compare the circle with the key. Close enough means watermarked.", at: [[50, 515], [604, 515], [604, 556], [636, 556], [636, 755], [50, 755]] }
  ];
  function revealFigure(fig) {
    var img = fig.querySelector("img"), blank = img && img.getAttribute("data-blank");
    if (!blank) return;
    var n = PIPE_STEPS.length, shown = 1;
    // Backgrounds, not <img>: Safari's Live Text finds the words in images and highlights them on click.
    function picture(src, cls) {
      var d = h("div", { class: img.className + " tr-reveal-img" + cls });
      // Two versions, x.webp and x-dark.webp (white text); the CSS picks one by theme.
      var url = new URL(src, document.baseURI).href;
      d.style.setProperty("--light", "url(\"" + url + "\")");
      d.style.setProperty("--dark", "url(\"" + url.replace(/\.webp$/, "-dark.webp") + "\")");
      return d;
    }
    var base = picture(blank, "");
    base.style.aspectRatio = img.getAttribute("width") + " / " + img.getAttribute("height");
    var layers = PIPE_STEPS.map(function (s) {
      var l = picture(img.getAttribute("src"), " tr-reveal-part");
      l.style.clipPath = "polygon(" + s.at.map(function (p) { return (100 * p[0] / PIPE_W).toFixed(2) + "% " + (100 * p[1] / PIPE_H).toFixed(2) + "%"; }).join(", ") + ")";
      return l;
    });
    var stage = h("div", { class: "tr-reveal", role: "img", "aria-label": img.alt }, [base].concat(layers));
    // Plain text actions, like the post's other controls.
    var back = h("button", { type: "button", class: "tr-link", text: "← back" });
    var next = h("button", { type: "button", class: "tr-link" });
    var all = h("button", { type: "button", class: "tr-link", text: "show all" });
    var text = h("p", { class: "tr-reveal-text", "aria-live": "polite" });
    function show(k) {
      shown = k;
      layers.forEach(function (l, i) { l.classList.toggle("tr-on", i < k); });
      back.disabled = k === 1; all.disabled = k === n;
      next.textContent = k === n ? "↻ start over" : "next →";
      text.textContent = k + "/" + n + " · " + PIPE_STEPS[k - 1].text;
    }
    function advance() { show(shown === n ? 1 : shown + 1); }
    stage.addEventListener("click", advance);
    next.addEventListener("click", advance);
    back.addEventListener("click", function () { show(Math.max(1, shown - 1)); });
    all.addEventListener("click", function () { show(n); });
    img.replaceWith(stage);
    stage.after(text, h("div", { class: "tr-reveal-controls" }, [back, next, all]));
    show(1);
  }

  /* ---------------------------------------------------------------- mount */

  var WIDGETS = { "fourier-how": widgetHow, "fourier-basics": widgetBasics, "embed": widgetEmbed, "attack-lab": widgetAttackLab };
  function mount() {
    document.querySelectorAll(".tr-paper-fig").forEach(revealFigure);
    document.querySelectorAll(".tr-widget[data-widget]").forEach(function (el) {
      var fn = WIDGETS[el.getAttribute("data-widget")];
      if (fn && !el.dataset.mounted) { el.dataset.mounted = "1"; el.replaceChildren(); fn(el); }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount); else mount();
})();
