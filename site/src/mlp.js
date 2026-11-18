/** Evaluate Linear layers in PyTorch order, with ReLU between layers. */
export function forward({ layers }, features) {
  let inputs = features;
  for (const [layerIndex, { weights, bias }] of layers.entries()) {
    const hidden = layerIndex < layers.length - 1;
    inputs = weights.map((row, neuron) => {
      let value = bias[neuron];
      for (let index = 0; index < row.length; index += 1) {
        value += row[index] * inputs[index];
      }
      return hidden ? Math.max(0, value) : value;
    });
  }
  return inputs;
}

/** Return the first index tied for the maximum, matching PyTorch argmax. */
export function argmax(qValues) {
  if (qValues.length === 0) throw new RangeError("argmax requires at least one value");
  let best = 0;
  for (let index = 1; index < qValues.length; index += 1) {
    if (qValues[index] > qValues[best]) best = index;
  }
  return best;
}
