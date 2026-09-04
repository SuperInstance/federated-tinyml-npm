// @superinstance/federated-tinyml
// F170/F171/F172: Federated TinyML for the Vessel Edge
// Frozen backbone (any) + 1.3 KB trainable head + FedAvg/Trimmed Mean aggregator

const FNV_OFFSET = 0xCBF29CE484222325n;
const FNV_PRIME = 0x00000100000001B3n;
const MASK = 0xFFFFFFFFFFFFFFFFn;

function fnv1a64(bytes) {
  let h = FNV_OFFSET;
  for (const b of bytes) {
    h ^= BigInt(b);
    h = (h * FNV_PRIME) & MASK;
  }
  return h;
}

class ClassifierHead {
  constructor(numClasses = 5, embeddingDim = 64, seed = 0) {
    this.numClasses = numClasses;
    this.embeddingDim = embeddingDim;
    this.weights = new Float32Array(numClasses * embeddingDim);
    this.biases = new Float32Array(numClasses);
    // Seed-init (Glorot-style)
    const rng = mulberry32(seed);
    const std = Math.sqrt(1.0 / embeddingDim);
    for (let i = 0; i < this.weights.length; i++) this.weights[i] = (rng() * 2 - 1) * std;
  }

  stateHash() {
    const buf = new ArrayBuffer(this.weights.length * 4 + this.biases.length * 4);
    const view = new DataView(buf);
    for (let i = 0; i < this.weights.length; i++) {
      view.setFloat32(i * 4, this.weights[i], true);
    }
    for (let i = 0; i < this.biases.length; i++) {
      view.setFloat32(this.weights.length * 4 + i * 4, this.biases[i], true);
    }
    return "0x" + fnv1a64(new Uint8Array(buf)).toString(16).padStart(16, "0");
  }

  predict(embedding) {
    let bestClass = 0;
    let bestLogit = -Infinity;
    for (let c = 0; c < this.numClasses; c++) {
      let logit = this.biases[c];
      for (let d = 0; d < this.embeddingDim; d++) {
        logit += this.weights[c * this.embeddingDim + d] * embedding[d];
      }
      if (logit > bestLogit) {
        bestLogit = logit;
        bestClass = c;
      }
    }
    return bestClass;
  }

  sgdStep(embeddings, labels, learningRate = 0.05) {
    for (let i = 0; i < embeddings.length; i++) {
      const emb = embeddings[i];
      const label = labels[i];
      // Compute logits
      const logits = new Float32Array(this.numClasses);
      for (let c = 0; c < this.numClasses; c++) {
        logits[c] = this.biases[c];
        for (let d = 0; d < this.embeddingDim; d++) {
          logits[c] += this.weights[c * this.embeddingDim + d] * emb[d];
        }
      }
      // Softmax
      let max = -Infinity;
      for (let c = 0; c < this.numClasses; c++) if (logits[c] > max) max = logits[c];
      let sum = 0;
      for (let c = 0; c < this.numClasses; c++) {
        logits[c] = Math.exp(logits[c] - max);
        sum += logits[c];
      }
      for (let c = 0; c < this.numClasses; c++) logits[c] /= sum;
      // Gradient: p - y
      for (let c = 0; c < this.numClasses; c++) {
        const grad = logits[c] - (c === label ? 1 : 0);
        this.biases[c] -= learningRate * grad;
        for (let d = 0; d < this.embeddingDim; d++) {
          this.weights[c * this.embeddingDim + d] -= learningRate * grad * emb[d];
        }
      }
    }
  }
}

function mulberry32(a) {
  return function() {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = a;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

// ====== AGGREGATORS ======
function fedAvg(heads) {
  const numClasses = heads[0].numClasses;
  const embeddingDim = heads[0].embeddingDim;
  const avg = new ClassifierHead(numClasses, embeddingDim);
  const n = heads.length;
  for (let i = 0; i < avg.weights.length; i++) {
    let s = 0;
    for (const h of heads) s += h.weights[i];
    avg.weights[i] = s / n;
  }
  for (let i = 0; i < avg.biases.length; i++) {
    let s = 0;
    for (const h of heads) s += h.biases[i];
    avg.biases[i] = s / n;
  }
  return avg;
}

function trimmedMean(heads, trimRatio = 0.1) {
  const n = heads.length;
  const k = Math.floor(n * trimRatio);
  if (k === 0) return fedAvg(heads);
  const numClasses = heads[0].numClasses;
  const embeddingDim = heads[0].embeddingDim;
  const result = new ClassifierHead(numClasses, embeddingDim);
  // Per-coord sort
  for (let i = 0; i < result.weights.length; i++) {
    const vals = heads.map(h => h.weights[i]).sort((a, b) => a - b);
    let s = 0;
    for (let j = k; j < n - k; j++) s += vals[j];
    result.weights[i] = s / (n - 2 * k);
  }
  for (let i = 0; i < result.biases.length; i++) {
    const vals = heads.map(h => h.biases[i]).sort((a, b) => a - b);
    let s = 0;
    for (let j = k; j < n - k; j++) s += vals[j];
    result.biases[i] = s / (n - 2 * k);
  }
  return result;
}

function coordinateMedian(heads) {
  const result = new ClassifierHead(heads[0].numClasses, heads[0].embeddingDim);
  for (let i = 0; i < result.weights.length; i++) {
    const vals = heads.map(h => h.weights[i]).sort((a, b) => a - b);
    result.weights[i] = vals[Math.floor(vals.length / 2)];
  }
  for (let i = 0; i < result.biases.length; i++) {
    const vals = heads.map(h => h.biases[i]).sort((a, b) => a - b);
    result.biases[i] = vals[Math.floor(vals.length / 2)];
  }
  return result;
}

// ====== WIRE FORMAT ======
function toJsonEnvelope(head, opts = {}) {
  return {
    schema: "f170-head-v1",
    device_id: opts.deviceId || "anonymous",
    backbone_id: opts.backboneId || "default",
    embedding_dim: head.embeddingDim,
    num_classes: head.numClasses,
    W: Array.from(head.weights),
    b: Array.from(head.biases),
    state_hash: head.stateHash()
  };
}

function fromJsonEnvelope(env) {
  const head = new ClassifierHead(env.num_classes, env.embedding_dim);
  head.weights = new Float32Array(env.W);
  head.biases = new Float32Array(env.b);
  return head;
}

module.exports = { 
  ClassifierHead, 
  fedAvg, trimmedMean, coordinateMedian, 
  toJsonEnvelope, fromJsonEnvelope,
  fnv1a64
};
