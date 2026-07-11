/**
 * Поддержка HEIC.
 *
 * Ни Chrome, ни Firefox не умеют декодировать HEIC через createImageBitmap
 * (только Safari умеет нативно). Поэтому для остальных браузеров лениво
 * подгружаем libheif-js (WASM-декодер) ТОЛЬКО когда реально встретили
 * .heic-файл — это не увеличивает базовый вес приложения для JPG/PNG/BMP.
 *
 * ВАЖНО (честно указываю ограничение среды): библиотека грузится с CDN
 * во время работы уже задеплоенного приложения в браузере пользователя —
 * значит эта часть требует доступа в интернет у конечного пользователя
 * (обычно так и есть). В песочнице разработки этот путь не покрыт
 * автотестами Playwright, т.к. хостовая сеть не имеет доступа к CDN;
 * проверьте HEIC-путь вручную после деплоя перед сдачей проекта.
 */

const LIBHEIF_CDN = "https://cdnjs.cloudflare.com/ajax/libs/libheif-js/1.16.0/libheif-wasm.js";

let libheifPromise = null;

async function loadLibheif() {
  if (!libheifPromise) {
    libheifPromise = import(/* webpackIgnore: true */ LIBHEIF_CDN).then((m) => m.default ?? m);
  }
  return libheifPromise;
}

/**
 * @param {ArrayBuffer} buffer raw .heic file bytes
 * @returns {Promise<{width:number, height:number, data:Uint8ClampedArray}>} RGBA pixels
 */
export async function decodeHeic(buffer) {
  const libheif = await loadLibheif();
  const decoder = new libheif.HeifDecoder();
  const images = decoder.decode(new Uint8Array(buffer));
  if (!images || images.length === 0) {
    throw new Error("HEIC: не удалось декодировать изображение (пустой результат)");
  }
  const image = images[0];
  const width = image.get_width();
  const height = image.get_height();
  const data = new Uint8ClampedArray(width * height * 4);

  await new Promise((resolve, reject) => {
    image.display({ data, width, height }, (result) => {
      if (!result) reject(new Error("HEIC: ошибка рендеринга кадра"));
      else resolve();
    });
  });

  return { width, height, data };
}

export function isHeic(file) {
  const type = (file.type || "").toLowerCase();
  const name = (file.name || "").toLowerCase();
  return type.includes("heic") || type.includes("heif") || name.endsWith(".heic") || name.endsWith(".heif");
}
