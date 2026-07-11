"""
Дообучение модели на РЕАЛЬНЫХ эталонных изображениях.

Как использовать
----------------
1. Соберите две папки с ОДИНАКОВЫМИ именами файлов:
     reference_data/originals/photo1.jpg   — исходное "плохое" фото
     reference_data/targets/photo1.jpg     — то же фото, но правильно
                                              скорректированное (эталон)
   (эталоны — те самые "эталонные изображения" из шага 3 вашего проекта,
   например поправленные вручную в Lightroom/Photoshop экспертом).

2. Запустите:
     python3 scripts/finetune_on_reference.py

   Скрипт:
     а) для каждой пары находит параметры (баланс белого, чёрная/белая
        точка, гамма, насыщенность), которые ТОЧНЕЕ ВСЕГО превращают
        оригинал в эталон — то есть решает обратную задачу оптимизацией,
        а не гадает;
     б) считает признаки (extractFeatures-эквивалент) с оригинала;
     в) сохраняет пары (признаки, найденные параметры) как реальный
        датасет и подмешивает его (с повышенным весом через дублирование)
        к синтетическому датасету, чтобы модель не забыла общие случаи,
        но приоритизировала ваши реальные примеры;
     г) переобучает модель и перезаписывает model/enhancer-model.json.

3. Больше ничего менять не нужно — model-runtime.js и worker.js
   работают с любым набором весов той же архитектуры (37->16->7).

Минимум эталонных пар для осмысленного эффекта — хотя бы 15-20 (чем
больше и разнообразнее сцены/освещение, тем лучше). С парой примеров
модель просто немного "потянется" в их сторону, не переобучившись
благодаря синтетическим данным-якорям.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
from generate_dataset import compute_features  # переиспользуем ту же логику признаков

ROOT = Path(__file__).parent.parent
ORIG_DIR = ROOT / "reference_data" / "originals"
TARGET_DIR = ROOT / "reference_data" / "targets"
SYNTH_DATASET = ROOT / "scripts" / "dataset.npz"  # см. generate_dataset.py; при отсутствии — пересоздаём
MODEL_OUT = ROOT / "model" / "enhancer-model.json"

FIT_SIZE = 160  # уменьшенное разрешение для быстрого фитинга параметров
REAL_SAMPLE_WEIGHT = 25  # во сколько раз дублировать реальные примеры при подмешивании


def load_rgb(path, size=None):
    img = Image.open(path).convert("RGB")
    if size:
        img = img.resize(size)
    return np.asarray(img).astype(np.float64)


def apply_transform(rgb, params):
    """Точное numpy-соответствие src/enhancer-core.js applyCorrection()."""
    wb = params[0:3]
    black, white, gamma, sat_gain = params[3], params[4], params[5], params[6]
    rng = max(white - black, 0.02)

    out = rgb.copy()
    for c in range(3):
        out[..., c] = out[..., c] * wb[c]
    x = out / 255.0
    x = np.clip((x - black) / rng, 0, 1)
    x = np.power(x, gamma)
    out = x * 255.0

    if abs(sat_gain - 1.0) > 1e-6:
        out = apply_saturation_np(out, sat_gain)
    return out


def apply_saturation_np(rgb, sat_gain):
    r, g, b = rgb[..., 0] / 255, rgb[..., 1] / 255, rgb[..., 2] / 255
    mx = np.max(rgb, axis=-1) / 255
    mn = np.min(rgb, axis=-1) / 255
    l = (mx + mn) / 2
    d = mx - mn
    s = np.divide(d, (1 - np.abs(2 * l - 1) + 1e-6), out=np.zeros_like(d), where=d > 0)
    s = np.minimum(1, s * sat_gain)
    # HSL -> RGB. H считаем векторно, финальную сборку — поэлементно
    # (только там, где сатурация правки этого не может обойти дёшево).
    import colorsys
    out = np.zeros_like(rgb)
    h = rgb_to_hls_vec(r, g, b)
    for idx in np.ndindex(l.shape):
        rr, gg, bb = colorsys.hls_to_rgb(h[idx], l[idx], s[idx])
        out[idx] = (rr * 255, gg * 255, bb * 255)
    return out


def rgb_to_hls_vec(r, g, b):
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    h = np.zeros_like(r)
    mask = d > 0
    rc = np.zeros_like(r); gc = np.zeros_like(r); bc = np.zeros_like(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        rc = np.where(mask, (mx - r) / d, 0)
        gc = np.where(mask, (mx - g) / d, 0)
        bc = np.where(mask, (mx - b) / d, 0)
    h = np.where(r == mx, bc - gc, h)
    h = np.where((g == mx) & (r != mx), 2.0 + rc - bc, h)
    h = np.where((b == mx) & (r != mx) & (g != mx), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    h = np.where(mask, h, 0)
    return h


BOUNDS_TONE = [(0.8, 1.25)] * 3 + [(0.0, 0.3), (0.7, 1.0), (0.55, 1.9)]
X0_TONE = [1.0, 1.0, 1.0, 0.05, 0.95, 1.0]
SAT_BOUNDS = (0.7, 1.6)


def fit_params(original_rgb, target_rgb):
    """
    Двухэтапный фит вместо совместной оптимизации всех 7 параметров сразу:
    совместная версия ненадёжно находит satGain (сатурация после клиппинга
    в applySaturation даёт почти нулевой градиент для уже насыщенных
    пикселей, и L-BFGS-B её просто не двигает с начальной точки).

    Этап A: подбираем баланс белого + контраст + гамму (satGain=1),
             минимизируя MSE по всему изображению.
    Этап B: с фиксированными параметрами этапа A подбираем ЕДИНСТВЕННЫЙ
             параметр satGain 1D-поиском по золотому сечению — для одного
             параметра это устойчиво и быстро, без проблем с градиентом.
    """
    def loss_tone(p6):
        p7 = list(p6) + [1.0]
        pred = apply_transform(original_rgb, p7)
        return np.mean((pred - target_rgb) ** 2)

    res_tone = minimize(loss_tone, X0_TONE, method="L-BFGS-B", bounds=BOUNDS_TONE,
                         options={"maxiter": 80})
    tone_params = res_tone.x

    def loss_sat(sat_gain):
        p7 = list(tone_params) + [float(sat_gain)]
        pred = apply_transform(original_rgb, p7)
        return np.mean((pred - target_rgb) ** 2)

    from scipy.optimize import minimize_scalar
    res_sat = minimize_scalar(loss_sat, bounds=SAT_BOUNDS, method="bounded",
                               options={"xatol": 1e-3})

    params = np.array(list(tone_params) + [res_sat.x])
    return params, res_sat.fun


def build_real_dataset():
    if not ORIG_DIR.exists():
        print(f"Не найдена папка {ORIG_DIR} — создайте её и положите пары фото (см. docstring файла).")
        return None, None

    names = sorted(p.name for p in ORIG_DIR.iterdir() if p.is_file())
    X_list, Y_list = [], []
    for name in names:
        target_path = TARGET_DIR / name
        if not target_path.exists():
            print(f"  пропуск {name}: нет эталона в {TARGET_DIR}")
            continue
        orig_full = load_rgb(ORIG_DIR / name)
        orig_small = load_rgb(ORIG_DIR / name, size=(FIT_SIZE, FIT_SIZE))
        target_small = load_rgb(target_path, size=(FIT_SIZE, FIT_SIZE))

        params, mse = fit_params(orig_small, target_small)
        print(f"  {name}: params={np.round(params,3).tolist()}  fit_mse={mse:.1f}")

        channels = [orig_full[..., c].flatten() for c in range(3)]
        feats, stats, sat = compute_features(channels)
        X_list.append(feats)
        Y_list.append(params.astype(np.float32))

    if not X_list:
        print("Не найдено ни одной валидной пары оригинал/эталон.")
        return None, None
    return np.array(X_list, dtype=np.float32), np.array(Y_list, dtype=np.float32)


def main():
    X_real, Y_real = build_real_dataset()
    if X_real is None:
        return

    if not SYNTH_DATASET.exists():
        print("Синтетический датасет не найден, генерирую заново...")
        import generate_dataset
        generate_dataset.main()
    synth = np.load(SYNTH_DATASET)
    X_synth, Y_synth = synth["X"], synth["Y"]

    X_real_rep = np.repeat(X_real, REAL_SAMPLE_WEIGHT, axis=0)
    Y_real_rep = np.repeat(Y_real, REAL_SAMPLE_WEIGHT, axis=0)

    X = np.concatenate([X_synth, X_real_rep], axis=0)
    Y = np.concatenate([Y_synth, Y_real_rep], axis=0)
    print(f"Итоговый датасет для обучения: {X.shape[0]} примеров "
          f"({X_synth.shape[0]} синтетических + {X_real.shape[0]} реальных x{REAL_SAMPLE_WEIGHT})")

    # переиспользуем существующий пайплайн обучения/экспорта
    import train_model as tm
    from sklearn.neural_network import MLPRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, random_state=0)
    scaler = StandardScaler().fit(X_train)
    model = MLPRegressor(hidden_layer_sizes=(16,), activation="relu", solver="adam",
                          max_iter=800, random_state=0, learning_rate_init=0.01, alpha=1e-4)
    model.fit(scaler.transform(X_train), Y_train)
    mae = np.abs(model.predict(scaler.transform(X_test)) - Y_test).mean(axis=0)
    print("Test MAE per output после дообучения:", mae)

    W1, b1 = model.coefs_[0], model.intercepts_[0]
    W2, b2 = model.coefs_[1], model.intercepts_[1]
    mean, scale = scaler.mean_, scaler.scale_
    W1_folded = W1 / scale[:, None]
    b1_folded = b1 - (mean / scale) @ W1

    export = {
        "meta": {
            "description": "MLP дообучена на реальных эталонных изображениях + синтетические данные-якоря.",
            "input_dim": int(X.shape[1]), "hidden_dim": 16, "output_dim": 7,
            "test_mae": mae.tolist(), "n_real_pairs": int(X_real.shape[0]),
        },
        "layers": [
            {"W": W1_folded.tolist(), "b": b1_folded.tolist(), "activation": "relu"},
            {"W": W2.tolist(), "b": b2.tolist(), "activation": "linear"},
        ],
    }
    MODEL_OUT.parent.mkdir(exist_ok=True)
    with open(MODEL_OUT, "w") as f:
        json.dump(export, f)
    print(f"Сохранено: {MODEL_OUT} ({MODEL_OUT.stat().st_size/1024:.1f} КБ)")


if __name__ == "__main__":
    main()
