/**
 * Публичный API модуля (согласно ТЗ):
 *   submitTask(file)        -> taskId
 *   getTaskStatus(taskId)   -> { status, progress }
 *   cancelTask(taskId)      -> Promise<boolean>
 *   getResult(taskId)       -> Promise<Blob>
 *   событие "taskstatuschange" -> { taskId, status, progress }
 *
 * status: "queued" | "processing" | "done" | "error" | "cancelled"
 */

const STATUS = Object.freeze({
  QUEUED: "queued",
  PROCESSING: "processing",
  DONE: "done",
  ERROR: "error",
  CANCELLED: "cancelled",
});

export class ImageEnhancerAPI extends EventTarget {
  /**
   * @param {object} opts
   * @param {number} [opts.maxConcurrency] число одновременно работающих воркеров
   * @param {string|URL} [opts.workerUrl] путь к worker.js (module worker)
   */
  constructor(opts = {}) {
    super();
    this.maxConcurrency = opts.maxConcurrency || Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2));
    this.workerUrl = opts.workerUrl || new URL("./worker.js", import.meta.url);

    /** @type {Map<string, {status:string, progress:number, result?:Blob, error?:string, resolvers:Function[], meta?:object}>} */
    this.tasks = new Map();
    this.queue = [];
    this.pool = []; // { worker, busy, taskId }
    for (let i = 0; i < this.maxConcurrency; i++) {
      this.pool.push({ worker: this.#createWorker(), busy: false, taskId: null });
    }
  }

  #createWorker() {
    const worker = new Worker(this.workerUrl, { type: "module" });
    worker.onmessage = (e) => this.#onWorkerMessage(worker, e.data);
    worker.onerror = (e) => this.#onWorkerFatalError(worker, e);
    return worker;
  }

  #onWorkerFatalError(worker, e) {
    const slot = this.pool.find((s) => s.worker === worker);
    const taskId = slot && slot.taskId;
    if (taskId) {
      this.#setStatus(taskId, STATUS.ERROR, 0, { error: e.message || "Worker error" });
      this.#freeSlot(worker);
      this.#pump();
    }
  }

  #onWorkerMessage(worker, data) {
    if (data.type !== "status") return;
    const { taskId, status, progress, error, resultBlob, params } = data;
    this.#setStatus(taskId, status, progress, { error, result: resultBlob, params });

    if (status === STATUS.DONE || status === STATUS.ERROR || status === STATUS.CANCELLED) {
      this.#freeSlot(worker);
      this.#pump();
    }
  }

  #freeSlot(worker) {
    const slot = this.pool.find((s) => s.worker === worker);
    if (slot) {
      slot.busy = false;
      slot.taskId = null;
    }
  }

  #setStatus(taskId, status, progress, extra = {}) {
    const task = this.tasks.get(taskId);
    if (!task) return;
    task.status = status;
    task.progress = progress;
    if (extra.error !== undefined) task.error = extra.error;
    if (extra.result !== undefined) task.result = extra.result;
    if (extra.params !== undefined) task.meta = { ...(task.meta || {}), params: extra.params };

    this.dispatchEvent(
      new CustomEvent("taskstatuschange", {
        detail: { taskId, status, progress, error: task.error },
      })
    );

    if (status === STATUS.DONE || status === STATUS.ERROR || status === STATUS.CANCELLED) {
      const resolvers = task.resolvers.splice(0);
      resolvers.forEach((fn) => fn());
    }
  }

  #pump() {
    while (this.queue.length > 0) {
      const freeSlot = this.pool.find((s) => !s.busy);
      if (!freeSlot) break;
      const taskId = this.queue.shift();
      const task = this.tasks.get(taskId);
      if (!task || task.status === STATUS.CANCELLED) continue;

      freeSlot.busy = true;
      freeSlot.taskId = taskId;
      this.#setStatus(taskId, STATUS.PROCESSING, 0);
      freeSlot.worker.postMessage({
        type: "process",
        taskId,
        file: task.file,
        mimeType: task.file.type,
        fileName: task.file.name || "",
      });
    }
  }

  /**
   * Метод постановки задачи.
   * @param {File|Blob} file исходное изображение (jpg/png/heic/bmp)
   * @returns {string} taskId
   */
  submitTask(file) {
    const taskId = (crypto.randomUUID && crypto.randomUUID()) || String(Date.now() + Math.random());
    this.tasks.set(taskId, {
      status: STATUS.QUEUED,
      progress: 0,
      file,
      resolvers: [],
    });
    this.queue.push(taskId);
    this.dispatchEvent(
      new CustomEvent("taskstatuschange", {
        detail: { taskId, status: STATUS.QUEUED, progress: 0 },
      })
    );
    this.#pump();
    return taskId;
  }

  /**
   * Метод получения статуса задачи.
   * @param {string} taskId
   * @returns {{status:string, progress:number}}
   */
  getTaskStatus(taskId) {
    const task = this.tasks.get(taskId);
    if (!task) throw new Error(`Неизвестная задача: ${taskId}`);
    return { status: task.status, progress: task.progress };
  }

  /**
   * Метод прерывания задачи.
   * @param {string} taskId
   * @returns {Promise<boolean>} успешность прерывания
   */
  async cancelTask(taskId) {
    const task = this.tasks.get(taskId);
    if (!task) return false;
    if (task.status === STATUS.DONE || task.status === STATUS.ERROR || task.status === STATUS.CANCELLED) {
      return false;
    }
    if (task.status === STATUS.QUEUED) {
      this.queue = this.queue.filter((id) => id !== taskId);
      this.#setStatus(taskId, STATUS.CANCELLED, 0);
      return true;
    }
    const slot = this.pool.find((s) => s.taskId === taskId);
    if (slot) slot.worker.postMessage({ type: "cancel", taskId });
    await this.#waitForFinalStatus(taskId);
    return true;
  }

  /**
   * Метод получения готового изображения.
   * @param {string} taskId
   * @returns {Promise<Blob>}
   */
  async getResult(taskId) {
    const task = this.tasks.get(taskId);
    if (!task) throw new Error(`Неизвестная задача: ${taskId}`);
    await this.#waitForFinalStatus(taskId);
    if (task.status === STATUS.ERROR) throw new Error(task.error || "Ошибка обработки");
    if (task.status === STATUS.CANCELLED) throw new Error("Задача была отменена");
    return task.result;
  }

  #waitForFinalStatus(taskId) {
    const task = this.tasks.get(taskId);
    if (!task) return Promise.resolve();
    if ([STATUS.DONE, STATUS.ERROR, STATUS.CANCELLED].includes(task.status)) {
      return Promise.resolve();
    }
    return new Promise((resolve) => task.resolvers.push(resolve));
  }

  /** Освобождает воркеры (вызывать при уничтожении экземпляра API) */
  destroy() {
    this.pool.forEach((s) => s.worker.terminate());
    this.pool = [];
    this.tasks.clear();
    this.queue = [];
  }
}

export { STATUS as TaskStatus };
