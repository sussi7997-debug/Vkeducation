"""
Генерация синтетического датасета для дистилляции модели коррекции изображений.

Идея: реальных эталонных фото пока нет (пул собирается на шаге 3 проекта).
Поэтому мы:
  1) генерируем большое количество ПРАВДОПОДОБНЫХ статистик изображений
     (гистограммы по каналам, средняя насыщенность и т.д.) — как если бы
     они были посчитаны с разных реальных фото (недо-/пере-экспонированных,
     с цветовым кастом, тусклых и т.д.);
  2) для каждой статистики вычисляем ЦЕЛЕВЫЕ параметры коррекции по
     проверенным классическим алгоритмам (не "магия", а стандартные
     формулы auto white balance / percentile contrast stretch / adaptive
     saturation, используемые в фоторедакторах);
  3) обучаем компактную MLP предсказывать эти параметры по признакам.

Это стандартная техника knowledge distillation: сложную/дорогую логику
"сжимаем" в маленькую сеть, которая работает на порядки быстрее и без
необходимости пересчитывать персентили на полном изображении в лоб.

Когда появится реальный пул эталонных изображений — используйте
scripts/finetune_on_reference.py (см. README) вместо этого файла,
подавая в качестве target уже РУЧНУЮ/экспертную коррекцию этих фото.
"""
import numpy as np

RNG = np.random.default_rng(42)
N_SAMPLES = 60000
N_BINS = 32  # histogram resolution per channel (feature compression)


def make_synthetic_histogram(rng):
    """Simulate a plausible per-channel 8-bit histogram for a photo."""
    # Base luminance distribution: mixture of gaussians to emulate
    # scenes with foreground/background of different brightness.
    n_modes = rng.integers(1, 3)
    values = []
    n_pix = 20000
    for _ in range(n_modes):
        mean = rng.uniform(20, 235)
        std = rng.uniform(15, 60)
        share = rng.uniform(0.3, 1.0)
        values.append(rng.normal(mean, std, int(n_pix * share / n_modes)))
    lum = np.clip(np.concatenate(values), 0, 255)

    # Per-channel color cast (simulate white balance issues / tint)
    cast = rng.normal(0, 18, 3)  # R,G,B offsets
    gain = rng.uniform(0.85, 1.15, 3)
    channels = []
    for c in range(3):
        ch = np.clip(lum * gain[c] + cast[c] + rng.normal(0, 6, lum.shape), 0, 255)
        channels.append(ch)
    return channels  # list of 3 arrays


def channel_features(ch):
    hist, _ = np.histogram(ch, bins=N_BINS, range=(0, 255))
    hist = hist / hist.sum()
    mean = ch.mean() / 255.0
    std = ch.std() / 255.0
    p1 = np.percentile(ch, 1) / 255.0
    p99 = np.percentile(ch, 99) / 255.0
    return hist, mean, std, p1, p99


def rgb_to_hsl_s(r, g, b):
    """Mean saturation (HSL) given per-pixel-ish channel arrays (already same length)."""
    r_, g_, b_ = r / 255.0, g / 255.0, b / 255.0
    mx = np.maximum(np.maximum(r_, g_), b_)
    mn = np.minimum(np.minimum(r_, g_), b_)
    l = (mx + mn) / 2
    d = mx - mn
    s = np.where(d == 0, 0, d / (1 - np.abs(2 * l - 1) + 1e-6))
    return s.mean()


def compute_features(channels):
    feats = []
    stats = []
    for ch in channels:
        hist, mean, std, p1, p99 = channel_features(ch)
        stats.append((mean, std, p1, p99))
        # compress histogram to 8 coarse bins to keep feature vector small
        coarse = hist.reshape(8, N_BINS // 8).sum(axis=1)
        feats.extend(coarse.tolist())
    for mean, std, p1, p99 in stats:
        feats.extend([mean, std, p1, p99])
    sat = rgb_to_hsl_s(channels[0], channels[1], channels[2])
    feats.append(sat)
    return np.array(feats, dtype=np.float32), stats, sat


def reference_heuristic_targets(stats, sat):
    """
    Классический алгоритм (Simplest Color Balance + percentile contrast
    stretch + adaptive vibrance), см. src/enhancer.js applyCorrection().
    Возвращает целевые параметры коррекции, которые будет предсказывать модель:
      wb_gain[3]   - множители баланса белого по каналам (clip 1%/99%)
      black_point, white_point - точки растяжки контраста по яркости (0..1)
      gamma        - гамма-коррекция средней яркости к целевой ~0.46
      sat_gain     - множитель насыщенности (vibrance-style, мягкий)
    """
    wb_gain = []
    black_points = []
    white_points = []
    means = []
    for mean, std, p1, p99 in stats:
        # simplest color balance: clip 1% low/high per channel -> stretch to 0..1
        lo, hi = p1, max(p99, p1 + 0.02)
        wb_gain.append(1.0 / max(hi - lo, 0.05))
        black_points.append(lo)
        white_points.append(hi)
        means.append(mean)

    black_point = float(np.mean(black_points))
    white_point = float(np.mean(white_points))
    avg_mean = float(np.mean(means))

    target_mid = 0.46
    # gamma so that avg_mean maps close to target_mid after linear stretch
    stretched_mean = np.clip((avg_mean - black_point) / max(white_point - black_point, 1e-3), 0, 1)
    stretched_mean = max(stretched_mean, 1e-3)
    gamma = float(np.log(target_mid + 1e-6) / np.log(stretched_mean + 1e-6))
    gamma = float(np.clip(gamma, 0.6, 1.8))

    target_sat = 0.42
    sat_gain = float(np.clip(target_sat / max(sat, 0.05), 0.7, 1.6))

    # normalize wb_gain relative to green channel (avoid overall exposure shift,
    # only correct *relative* color cast)
    g_gain = wb_gain[1]
    wb_gain_rel = [float(np.clip(g / g_gain, 0.85, 1.18)) for g in wb_gain]

    return np.array([
        *wb_gain_rel,       # 3
        black_point,        # 1
        white_point,        # 1
        gamma,              # 1
        sat_gain,           # 1
    ], dtype=np.float32)


def main():
    X = np.zeros((N_SAMPLES, 8 * 3 + 4 * 3 + 1), dtype=np.float32)
    Y = np.zeros((N_SAMPLES, 7), dtype=np.float32)
    for i in range(N_SAMPLES):
        channels = make_synthetic_histogram(RNG)
        feats, stats, sat = compute_features(channels)
        target = reference_heuristic_targets(stats, sat)
        X[i] = feats
        Y[i] = target
    np.savez_compressed("/home/claude/project/scripts/dataset.npz", X=X, Y=Y)
    print("Dataset:", X.shape, Y.shape)
    print("Y sample:", Y[:3])


if __name__ == "__main__":
    main()
