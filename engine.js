"use strict";
// PyTorch uses channels first and stores each kernel in output/input/row/column order.
function block(input, size, channels, count, weights, bias) {
  const side = Math.floor((size - 2) / 2);
  const output = new Float32Array(count * side * side);
  for (let k = 0; k < count; k++) {
    for (let y = 0; y < side * 2; y++) {
      for (let x = 0; x < side * 2; x++) {
        let sum = bias[k], w = k * channels * 9;
        for (let c = 0; c < channels; c++) {
          for (let dy = 0; dy < 3; dy++) {
            let p = (c * size + y + dy) * size + x;
            for (let dx = 0; dx < 3; dx++) sum += input[p++] * weights[w++];
          }
        }
        // Output starts at zero, combining ReLU and 2x2 max pooling.
        const idx = (k * side + (y >> 1)) * side + (x >> 1);
        if (sum > output[idx]) output[idx] = sum;
      }
    }
  }
  return output;
}

function classify(pixels) {
  if (pixels.length !== 784 || pixels.some(v => !Number.isFinite(v) || v < 0 || v > 255))
    throw Error("Expected a 28 × 28 grayscale digit.");
  const w = digitModel.weights;
  const data = Float32Array.from(pixels, v => v / 255);
  const first = block(data, 28, 1, 8, w["0.weight"], w["0.bias"]);
  const last = block(first, 13, 8, 16, w["3.weight"], w["3.bias"]);
  const logits = w["8.bias"].map((bias, k) =>
    last.reduce((sum, v, i) => sum + v * w["8.weight"][400 * k + i], bias));
  const max = Math.max(...logits);
  const exp = logits.map(v => Math.exp(v - max));
  const total = exp.reduce((a, b) => a + b);
  return exp.map(v => v / total);
}

// Convert either light or dark ink into a centered, MNIST-sized grayscale image.
function prepare(canvas) {
  const n = canvas.width;
  const rgba = canvas.getContext("2d").getImageData(0, 0, n, n).data;
  const gray = new Uint8ClampedArray(n * n);
  let average = 0;
  for (let i = 0; i < gray.length; i++) {
    gray[i] = (rgba[4*i] + rgba[4*i+1] + rgba[4*i+2]) / 3;
    average += gray[i];
  }
  const invert = average > 127 * n * n;
  let left = n, right = -1, top = n, bottom = -1, mass = 0, cx = 0, cy = 0;
  const clean = document.createElement("canvas");
  clean.width = clean.height = n;
  const pen = clean.getContext("2d");
  const bitmap = pen.createImageData(n, n);
  for (let i = 0; i < gray.length; i++) {
    const v = invert ? 255 - gray[i] : gray[i];
    if (v < 60) continue;
    const x = i % n, y = Math.floor(i / n);
    left = Math.min(left, x); right = Math.max(right, x);
    top = Math.min(top, y); bottom = Math.max(bottom, y);
    mass += v; cx += v * x; cy += v * y;
    bitmap.data.set([v, v, v, 255], i * 4);
  }
  if (!mass || mass > n*n*115) throw Error("Draw one digit or upload a clear image.");
  pen.putImageData(bitmap, 0, 0);
  const width = right-left+1, height = bottom-top+1;
  const scale = 20 / Math.max(width, height);
  const tiny = document.createElement("canvas");
  tiny.width = tiny.height = 28;
  const ctx = tiny.getContext("2d");
  ctx.fillStyle = "black"; ctx.fillRect(0,0,28,28);
  ctx.imageSmoothingQuality = "high";
  const dx = Math.round(13.5 - (cx/mass-left)*scale);
  const dy = Math.round(13.5 - (cy/mass-top)*scale);
  ctx.drawImage(clean,left,top,width,height,dx,dy,width*scale,height*scale);
  return ctx.getImageData(0,0,28,28).data.filter((_, i) => i % 4 === 0);
}
