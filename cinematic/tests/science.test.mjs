import test from 'node:test';
import assert from 'node:assert/strict';
import {advancePhase, filterRules, movement, pulse, secondsPerCycle} from '../src/science.mjs';

test('beat and breathing period is exactly 60 divided by rate', () => {
  for (const rate of [6, 14, 40, 72, 120, 200]) {
    assert.equal(advancePhase(0, secondsPerCycle(rate), rate), 0);
    assert.equal(advancePhase(0, secondsPerCycle(rate) / 4, rate), .25);
  }
});

test('changing rate preserves the current phase and immediately changes its velocity', () => {
  assert.equal(advancePhase(.25, .25, 60), .5);
  assert.equal(advancePhase(.25, .25, 120), .75);
  assert.equal(movement(.25, 10, false, 120), .25);
  assert.equal(pulse(.5), 1);
});

test('association thresholds are inclusive and both conditions apply', () => {
  const matching = {support:.1, confidence:.6};
  assert.deepEqual(filterRules([matching, {support:.09,confidence:1}, {support:1, confidence:.59}], .1, .6), [matching]);
});
