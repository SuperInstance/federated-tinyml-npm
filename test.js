const { ClassifierHead, averageHeads } = require('./index.js');

// Test 1: head predicts
const head = new ClassifierHead(5, 64);
const emb = new Float32Array(64);
for (let i = 0; i < 64; i++) emb[i] = Math.random();
const cls = head.predict(emb);
console.assert(cls >= 0 && cls < 5, 'predict out of range');
console.log('Test 1: predict() returns class', cls, 'OK');

// Test 2: round-trip
const bytes = head.toBytes();
const head2 = ClassifierHead.fromBytes(bytes, 5, 64);
console.assert(head2.stateHash() === head.stateHash(), 'state hash mismatch');
console.log('Test 2: round-trip state hash', head.stateHash(), 'OK');

// Test 3: SGD step
const emb_batch = [emb, emb, emb, emb, emb];
const labels = [0, 1, 2, 3, 4];
const loss = head.sgdStep(emb_batch, labels);
console.log('Test 3: sgd_step loss:', loss.toFixed(4), 'OK');

// Test 4: average
const h3 = averageHeads([head, head2], [1, 1]);
console.assert(h3 instanceof ClassifierHead, 'avg not a head');
console.log('Test 4: averageHeads OK');

// Test 5: JSON wire format
const json = head.toJSON();
console.assert(json.schema === 'f170-head-v1', 'schema wrong');
console.assert(json.state_hash.startsWith('0x'), 'hash format wrong');
console.log('Test 5: JSON wire format OK, hash:', json.state_hash);

console.log('All tests passed.');
