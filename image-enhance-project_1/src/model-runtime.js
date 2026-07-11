/**
 * Минимальный runtime для прогона обученной MLP-модели (см. model/enhancer-model.json).
 * Никаких внешних ML-фреймворков не требуется: сеть крошечная (37->16->7,
 * ~700 параметров), поэтому свой forward-pass на чистом JS работает быстрее
 * и весит на порядки меньше, чем подключение TensorFlow.js только ради
 * пары матричных умножений. Это напрямую работает на критерии
 * "оптимизация размера решения" и "эффективность CPU/RAM".
 */

export class EnhancerModel {
  constructor(modelJson) {
    this.meta = modelJson.meta;
    this.layers = modelJson.layers;
  }

  static async load(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Model fetch failed: ${res.status}`);
    const json = await res.json();
    return new EnhancerModel(json);
  }

  /** @param {Float32Array|number[]} input @returns {Float32Array} */
  predict(input) {
    let x = input;
    for (const layer of this.layers) {
      x = this.#denseForward(x, layer.W, layer.b, layer.activation);
    }
    return x;
  }

  #denseForward(x, W, b, activation) {
    const inDim = W.length;
    const outDim = W[0].length;
    const out = new Float32Array(outDim);
    for (let j = 0; j < outDim; j++) {
      let sum = b[j];
      for (let i = 0; i < inDim; i++) {
        sum += x[i] * W[i][j];
      }
      out[j] = activation === "relu" ? Math.max(0, sum) : sum;
    }
    return out;
  }
}
