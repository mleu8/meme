import assert from 'node:assert/strict';
import test from 'node:test';
import {
  loadTrainingExamples,
  saveTrainingExamples,
  TRAINING_DATA_STORAGE_KEY,
  TRAINING_DATA_TTL_MS
} from './trainingStorage.js';

const createStorage = initialValue => {
  let value = initialValue;
  return {
    getItem: key => key === TRAINING_DATA_STORAGE_KEY ? value : null,
    setItem: (key, nextValue) => {
      if (key === TRAINING_DATA_STORAGE_KEY) value = nextValue;
    },
    removeItem: key => {
      if (key === TRAINING_DATA_STORAGE_KEY) value = null;
    },
    get value() { return value; }
  };
};

const example = (label, capturedAt) => ({
  label,
  features: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
  capturedAt
});

test('saves measurements that can be loaded again', () => {
  const now = 1_800_000_000_000;
  const saved = example('happy', now);
  const storage = createStorage(null);

  saveTrainingExamples([saved], storage);

  const result = loadTrainingExamples(['happy'], now, storage);
  assert.deepEqual(result.examples, [saved]);
  assert.equal(result.error, null);
});

test('loads unexpired examples and removes expired or unsupported entries', () => {
  const now = 1_800_000_000_000;
  const recent = example('happy', now - 1000);
  const storage = createStorage(JSON.stringify([
    recent,
    example('sad', now - TRAINING_DATA_TTL_MS),
    example('awkward', now - 1000)
  ]));

  const result = loadTrainingExamples(['happy', 'sad'], now, storage);

  assert.deepEqual(result.examples, [recent]);
  assert.equal(result.error, null);
  assert.deepEqual(JSON.parse(storage.value), [recent]);
});

test('removes the saved record when all examples have expired', () => {
  const now = 1_800_000_000_000;
  const storage = createStorage(JSON.stringify([
    example('happy', now - TRAINING_DATA_TTL_MS - 1)
  ]));

  const result = loadTrainingExamples(['happy'], now, storage);

  assert.deepEqual(result.examples, []);
  assert.equal(storage.value, null);
});

test('reports cleanup failures while still excluding expired measurements', () => {
  const now = 1_800_000_000_000;
  const recent = example('happy', now - 1000);
  const storage = {
    getItem: () => JSON.stringify([recent, example('sad', now - TRAINING_DATA_TTL_MS - 1)]),
    setItem: () => { throw new Error('storage is unavailable'); },
    removeItem: () => {}
  };

  const result = loadTrainingExamples(['happy', 'sad'], now, storage);

  assert.deepEqual(result.examples, [recent]);
  assert.equal(result.issue, 'cleanup');
  assert.ok(result.error instanceof Error);
});

test('reports malformed saved data instead of treating it as an empty successful load', () => {
  const storage = createStorage('{');

  const result = loadTrainingExamples(['happy'], 1_800_000_000_000, storage);

  assert.deepEqual(result.examples, []);
  assert.equal(result.issue, 'read');
  assert.ok(result.error instanceof SyntaxError);
  assert.equal(storage.value, '{');
});
