import test from "node:test";
import assert from "node:assert/strict";
import { packingStats } from "../concepts/math/packing.ts";
import { ropeSimilarity, axialDirections, directionalDirections } from "../concepts/math/position.ts";
import { headDivisors, headGroups, depthRead, visible } from "../concepts/math/attention.ts";
import { erf, sigmoid, vectorNorms } from "../concepts/math/transforms.ts";

const near = (a, b, tolerance = 1e-10) => assert.ok(Math.abs(a - b) < tolerance, a + " != " + b);

test("packing counts valid tokens, offsets and noncausal score pairs", () => {
  assert.deepEqual(packingStats([12, 5, 8]), {
    max: 12, offsets: [0, 12, 17, 25], tokens: 25, padded: 36,
    validPairs: 233, paddedPairs: 432,
  });
  const equal = packingStats([4, 4, 4]);
  assert.equal(equal.padded, equal.tokens);
  assert.equal(equal.validPairs, equal.paddedPairs);
});

test("the positional kernel equals one at zero displacement", () => {
  for (const directions of [axialDirections, directionalDirections]) {
    near(ropeSimilarity([0, 0], [2, 1], 1, directions), 1);
    near(ropeSimilarity([2, -3], [1, 2], .7, directions),
      ropeSimilarity([-2, 3], [1, 2], .7, directions));
  }
});

test("axis scales are equivalent to inverse coordinate rescaling", () => {
  near(ropeSimilarity([4, 3], [2, 3], 1, directionalDirections),
    ropeSimilarity([2, 1], [1, 1], 1, directionalDirections));
  near(ropeSimilarity([Math.PI, 0], [1, 1], 1, axialDirections), 0);
});

test("GQA groups query heads without duplicating or skipping heads", () => {
  assert.deepEqual(headDivisors(12), [1, 2, 3, 4, 6, 12]);
  assert.deepEqual(headGroups(8, 2), [[0, 1, 2, 3], [4, 5, 6, 7]]);
  assert.throws(() => headGroups(8, 3), RangeError);
});

test("visibility intersects causal/window restrictions with key validity", () => {
  assert.deepEqual(
    [0, 1, 2, 3, 4].filter(key => visible(2, key, 4, "causal window", 1)),
    [1, 2],
  );
  assert.deepEqual(
    [0, 1, 2, 3, 4].filter(key => visible(2, key, 3, "bidirectional", 0)),
    [0, 1, 2],
  );
});

test("erf approximation matches known values and odd symmetry", () => {
  assert.equal(erf(0), 0);
  near(erf(1), 0.8427007929497149, 2e-7);
  near(erf(-2), -erf(2));
});

test("sink multiplier equals ordinary probability mass", () => {
  const logits = [1, 2, 3];
  const mass = logits.reduce((sum, x) => sum + Math.exp(x), 0);
  near(sigmoid(Math.log(mass) - .5), mass / (mass + Math.exp(.5)));
  near(sigmoid(0), .5);
  assert.equal(sigmoid(-1000), 0);
});

test("depth weights sum to one and are stable under a shared shift", () => {
  const { weights, readout } = depthRead([1000, 1001, 1002], [-1, .5, 2]);
  near(weights.reduce((sum, weight) => sum + weight, 0), 1);
  near(readout, depthRead([0, 1, 2], [-1, .5, 2]).readout);
  near(depthRead([0, 0, 0], [1, 2, 3]).readout, 2);
});

test("LayerNorm is shift invariant; RMSNorm retains the input offset", () => {
  const plain = vectorNorms([-2, -1, 1, 2]);
  const shifted = vectorNorms([0, 1, 3, 4]);
  assert.deepEqual(shifted.layer, plain.layer);
  assert.notDeepEqual(shifted.rms, plain.rms);
});
