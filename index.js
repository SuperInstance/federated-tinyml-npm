/**
 * @superinstance/federated-tinyml
 *
 * F170 — Federated TinyML for the Vessel Edge.
 *
 * A tiny 325-parameter classifier head that runs on top of a
 * frozen 64-dim audio embedding. Polyformal with the Python
 * implementation in github.com/SuperInstance/federated-tinyml-vessel.
 *
 * Usage:
 *   const { ClassifierHead, averageHeads } = require('@superinstance/federated-tinyml');
 *   const head = new ClassifierHead(5, 64);
 *   const out = head.predict(embedding);  // argmax class id
 *   const newHead = averageHeads([head1, head2, head3], [10, 20, 15]);
 */

// FNV-1a 64-bit constants (byte-exact with Python)
const FNV_OFFSET = 0xCBF29CE484222325n;
const FNV_PRIME = 0x00000100000001B3n;
const MASK = 0xFFFFFFFFFFFFFFFFn;

class ClassifierHead {
  /**
   * @param {number} numClasses - e.g. 5
   * @param {number} embeddingDim - e.g. 64
   * @param {number} seed - PRNG seed
   */
  constructor(numClasses, embeddingDim, seed = 0) {
    this.numClasses = numClasses;
    this.embeddingDim = embeddingDim;
    this.steps = 0;
    this.samplesSeen = 0;
    // Initialize weights and bias with Glorot uniform
    const limit = Math.sqrt(6.0 / (embeddingDim + numClasses));
    this.W = new Float32Array(embeddingDim * numClasses);
    this.b = new Float32Array(numClasses);
    // Deterministic PRNG (mulberry32)
    let s = seed >>> 0;
    for (let i = 0; i < this.W.length; i++) {
      s = (s + 0x6D2B79F5) | 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      const r = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      this.W[i] = (r * 2 - 1) * limit;
    }
  }

  softmax(logits) {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > max) max = logits[i];
    }
    const probs = new Float32Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      probs[i] = Math.exp(logits[i] - max);
      sum += probs[i];
    }
    for (let i = 0; i < logits.length; i++) probs[i] /= sum;
    return probs;
  }

  forward(embedding) {
    const logits = new Float32Array(this.numClasses);
    for (let c = 0; c < this.numClasses; c++) {
      let s = this.b[c];
      for (let d = 0; d < this.embeddingDim; d++) {
        s += embedding[d] * this.W[d * this.numClasses + c];
      }
      logits[c] = s;
    }
    return this.softmax(logits);
  }

  predict(embedding) {
    const probs = this.forward(embedding);
    let maxIdx = 0;
    let maxVal = probs[0];
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > maxVal) { maxVal = probs[i]; maxIdx = i; }
    }
    return maxIdx;
  }

  sgdStep(embeddings, labels, learningRate = 0.05) {
    const N = embeddings.length;
    let totalLoss = 0;
    for (let n = 0; n < N; n++) {
      const x = embeddings[n];
      const y = labels[n];
      const probs = this.forward(x);
      for (let c = 0; c < this.numClasses; c++) {
        const grad = probs[c] - (c === y ? 1 : 0);
        for (let d = 0; d < this.embeddingDim; d++) {
          this.W[d * this.numClasses + c] -= learningRate * grad * x[d] / N;
        }
        this.b[c] -= learningRate * grad / N;
      }
      // Cross-entropy loss
      totalLoss += -Math.log(Math.max(probs[y], 1e-9));
    }
    this.steps += 1;
    this.samplesSeen += N;
    return totalLoss / N;
  }

  toBytes() {
    const out = new Uint8Array(this.W.byteLength + this.b.byteLength);
    out.set(new Uint8Array(this.W.buffer), 0);
    out.set(new Uint8Array(this.b.buffer), this.W.byteLength);
    return out;
  }

  static fromBytes(bytes, numClasses, embeddingDim) {
    const h = new ClassifierHead(numClasses, embeddingDim);
    h.W = new Float32Array(bytes.buffer, 0, numClasses * embeddingDim);
    h.b = new Float32Array(bytes.buffer, numClasses * embeddingDim * 4, numClasses);
    return h;
  }

  stateHash() {
    let h = FNV_OFFSET;
    const view = new DataView(new Uint8Array([...this.W, ...this.b]).buffer);
    for (let i = 0; i < view.byteLength; i++) {
      h ^= BigInt(view.getUint8(i));
      h = (h * FNV_PRIME) & MASK;
    }
    return h.toString(16).padStart(16, '0');
  }

  toJSON() {
    return {
      schema: 'f170-head-v1',
      num_classes: this.numClasses,
      embedding_dim: this.embeddingDim,
      steps: this.steps,
      samples_seen: this.samplesSeen,
      W: Array.from(this.W),
      b: Array.from(this.b),
      state_hash: '0x' + this.stateHash(),
    };
  }
}

function averageHeads(heads, weights) {
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  const h = new ClassifierHead(heads[0].numClasses, heads[0].embeddingDim);
  h.W = new Float32Array(heads[0].W.length);
  h.b = new Float32Array(heads[0].b.length);
  for (let i = 0; i < heads.length; i++) {
    const w = weights[i] / totalWeight;
    for (let j = 0; j < h.W.length; j++) {
      h.W[j] += w * heads[i].W[j];
    }
    for (let j = 0; j < h.b.length; j++) {
      h.b[j] += w * heads[i].b[j];
    }
  }
  return h;
}

module.exports = { ClassifierHead, averageHeads, FNV_OFFSET, FNV_PRIME };
