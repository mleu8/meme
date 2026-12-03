export const TRAINING_DATA_STORAGE_KEY = 'purrception-training-data-v1';

export const isValidTrainingExample = (example, allowedLabels, now = Date.now()) => (
  example !== null
  && typeof example === 'object'
  && allowedLabels.includes(example.label)
  && Array.isArray(example.features)
  && example.features.length === 8
  && example.features.every(value => typeof value === 'number' && Number.isFinite(value))
  && Number.isSafeInteger(example.capturedAt)
  && example.capturedAt <= now
);

export const saveTrainingExamples = (examples, storage) => {
  if (!Array.isArray(examples)) throw new TypeError('Training examples must be an array.');
  const store = storage ?? window.localStorage;
  if (examples.length === 0) {
    store.removeItem(TRAINING_DATA_STORAGE_KEY);
    return;
  }
  store.setItem(TRAINING_DATA_STORAGE_KEY, JSON.stringify(examples));
};

export const appendTrainingExamples = (existingExamples, newExamples, allowedLabels, now = Date.now()) => [
  ...existingExamples.filter(example => isValidTrainingExample(example, allowedLabels, now)),
  ...newExamples.filter(example => isValidTrainingExample(example, allowedLabels, now))
];

export const loadTrainingExamples = (allowedLabels, now = Date.now(), storage) => {
  let store;
  let storedExamples;
  try {
    store = storage ?? window.localStorage;
    const serialized = store.getItem(TRAINING_DATA_STORAGE_KEY);
    if (serialized === null) return { examples: [], error: null, issue: null };
    storedExamples = JSON.parse(serialized);
    if (!Array.isArray(storedExamples)) throw new TypeError('Saved training data must be an array.');
  } catch (error) {
    return { examples: [], error, issue: 'read' };
  }

  const examples = storedExamples.filter(example =>
    isValidTrainingExample(example, allowedLabels, now)
  );
  if (examples.length !== storedExamples.length) {
    try {
      saveTrainingExamples(examples, store);
    } catch (error) {
      return { examples, error, issue: 'cleanup' };
    }
  }
  return { examples, error: null, issue: null };
};
