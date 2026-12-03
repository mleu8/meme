import assert from 'node:assert/strict';
import test from 'node:test';
import {
  appendTrainingExamples,
  isValidTrainingExample,
  loadTrainingExamples,
  saveTrainingExamples,
  TRAINING_DATA_STORAGE_KEY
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

test('appends contributors to the existing global emotion dataset', () => {
  const now = 1_800_000_000_000;
  const firstHappySession = example('happy', now - 1000);
  const sadSession = example('sad', now - 500);
  const secondHappySession = example('happy', now);
  const existing = [firstHappySession, sadSession];
  const next = appendTrainingExamples(
    existing,
    [secondHappySession],
    ['happy', 'sad', 'excited', 'scared'],
    now
  );
  const storage = createStorage(null);

  saveTrainingExamples(next, storage);
  const result = loadTrainingExamples(['happy', 'sad', 'excited', 'scared'], now, storage);

  assert.deepEqual(result.examples, [firstHappySession, sadSession, secondHappySession]);
});

test('loads old training samples and removes unsupported entries', () => {
  const now = 1_800_000_000_000;
  const recent = example('happy', now - 1000);
  const old = example('sad', now - 90 * 24 * 60 * 60 * 1000);
  const storage = createStorage(JSON.stringify([
    recent,
    old,
    example('awkward', now - 1000)
  ]));

  const result = loadTrainingExamples(['happy', 'sad'], now, storage);

  assert.deepEqual(result.examples, [recent, old]);
  assert.equal(result.error, null);
  assert.deepEqual(JSON.parse(storage.value), [recent, old]);
});

test('keeps previously saved training samples available after long periods', () => {
  const now = 1_800_000_000_000;
  const old = example('happy', now - 365 * 24 * 60 * 60 * 1000);
  const storage = createStorage(JSON.stringify([old]));

  const result = loadTrainingExamples(['happy'], now, storage);

  assert.deepEqual(result.examples, [old]);
  assert.deepEqual(JSON.parse(storage.value), [old]);
  assert.equal(isValidTrainingExample(old, ['happy'], now), true);
});

test('reports cleanup failures while excluding invalid measurements', () => {
  const now = 1_800_000_000_000;
  const recent = example('happy', now - 1000);
  const storage = {
    getItem: () => JSON.stringify([recent, { ...example('sad', now), features: [0.1] }]),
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
