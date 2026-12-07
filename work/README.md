# Рабочая область проекта

Здесь лежит решение этапов M0–M9: собственные функции, модели, тесты и карточки. Полное задание — в корне репозитория. Проект выполнен в паре — Зверев Данила Сергеевич и Александров Данила Дмитриевич; распределение этапов и ролей — в `reports/CONTRIBUTION.md`.

## Воспроизведение одной командой

Второй участник из чистого клона, из корня репозитория:

```bash
python reproduce.py --install
```

Скрипт сам проверяет и доустанавливает зависимости, качает датасет (если его нет), собирает
manifest, прогоняет baseline и все этапы M0–M9, строит фигуры и сверяет ключевые числа с
эталоном `work/reports/reference_results.json`. В конце печатает таблицу «воспроизведено vs
эталон» и пишет `work/results/reproduction_report.json`. Флаги:

- `--skip-data` — данные уже скачаны;
- `--only baseline m2 m0` — выполнить только часть шагов;
- `--strict` — код возврата 1, если хоть одно число вышло за допуск;
- `--skip-compare` — только прогнать, без сверки.

Допуски: manifest и его хеш — точные (детерминированы), baseline/HOG/CLIP/M3/IoU/покрытие —
узкие, обучаемые CNN-метрики и эффект M9 — широкие (разброс обучения между машинами).
Побитовой идентичности на другом железе не обещаем.

### Docker

Если не хочется ставить окружение локально, есть образ (корень репозитория):

```bash
docker build -t vision-lab .
docker run --rm -v "$PWD/out/results:/app/work/results" \
    -v vision-lab-pet:/app/work/data -v vision-lab-models:/app/.cache vision-lab
```

Контейнер сам скачает данные и веса и выполнит `python reproduce.py`. Через compose:
`docker compose run --rm vision-lab`.

## Что где лежит

- `src/` — реализация этапов. Один файл на тему:
  - `interface.py` — обязательный интерфейс `classify(image)`, `retrieve(image, k=5)`, `localize(image)`; каждая функция возвращает метод и ограничения.
  - `common.py` — чтение manifest, хеши, `subset_hash`.
  - `m0_dataset.py` — Dataset по строкам manifest, trimap → бинарная маска.
  - `m0_perturbations.py` — пять семейств воздействий (§3.2), детерминированный seed, замена/стирание фона.
  - `m1_conv.py` — своя кросс-корреляция, CNN, цикл обучения, тест эквивариантности.
  - `m2_hog.py` — Собель, HOG-lite, линейная проба, Canny-обёртка.
  - `m3_geometry.py` — геометрические пары, SIFT-матчинг, ratio test, RANSAC, метрики по H_gt.
  - `m4_contrastive.py` — NT-Xent/InfoNCE, аугментации пар, macro precision@5, диагностика коллапса.
  - `m5_localization.py` — IoU, NMS, AP@0.5, маски/рамки, эквивариантность.
  - `m6_attention.py` — attention, patchify, перестановки, дистилляция, STFT.
  - `m7_generative.py` — KL/VAE-лосс, VAE, PCA, GAN-шаг, покрытие мод.
  - `m8_diffusion.py` — прямой/обратный DDPM, моменты, сеть epsilon, радиальный спектр.
  - `train_utils.py` — seed, батчи, метрики, время инференса.
  - `synth_pet.py` — синтетический набор в раскладке Pet (для проверки конвейера без скачивания).
  - `check_artifacts.py` — сверка JSON/CSV/config без обучения.
  - `pipeline.py` — драйвер этапов M0/M1/M2/M3/M4/M5/M6/M9, атлас и 2D-стенд M7/M8, полное демо.
- `configs/` — параметры запусков `M0..M9.json` (бюджеты: M1/M4 — 10 эпох, VAE — 15 эпох, GAN — 500 обновлений, DDPM — 1000, M9 — 40 эпох × 6 запусков).
- `notebooks/` — ноутбуки этапов. `interface_demo.ipynb` запускает `classify/retrieve/localize`.
- `manifests/` — `manifest.csv` и `manifest.json` (sidecar с хешем).
- `reports/` — паспорт данных, карточки экспериментов M0–M8, предрегистрация M9, две карточки статей, журнал ИИ, рецензия, отчёт.
- `tests/` — `test_stages.py`, `test_artifacts.py`: проверки свойств учебных функций и артефактов (запускаются без датасета).
- `results/` — небольшие таблицы, предсказания, `atlas.csv`, `time_log.csv`, `interface_smoke.json` (сохранённый пример ответа интерфейса). Зафиксированные версии окружения — в корневом `requirements-resolved.txt`.

## Быстрая проверка (без датасета и без GPU)

Из корня репозитория:

```bash
python -m unittest discover -s starter/tests -v      # инфраструктура, 28 тестов
python -m unittest discover -s work/tests -v         # свойства учебных функций, 84 теста
python work/src/pipeline.py gen2d --gan-updates 500 --ddpm-updates 1000  # 2D-стенд M7/M8
python work/src/check_artifacts.py                   # сверка JSON/CSV/config без обучения
```

Большинство тестов требуют только `numpy`, `pillow`, `scikit-learn`; три теста в `work/tests`
используют `torch`/`cv2` и при отсутствии этих пакетов пропускаются (`skip`), а не падают, поэтому
базовый прогон остаётся зелёным, а полное окружение дополнительно покрывает эти три проверки.
Статус последней сверки артефактов — `work/results/artifact_check.json`.

## Полный запуск на Pet

```bash
# 1. Данные и manifest (compact — основной протокол)
python starter/make_manifest.py --data-root work/data/oxford-iiit-pet \
    --mode compact --out work/manifests/manifest.csv

# 2. Этапы (на реальном наборе, CPU)
python work/src/pipeline.py m0     --data-root work/data/oxford-iiit-pet
python work/src/pipeline.py m1     --data-root work/data/oxford-iiit-pet   # CNN, 2 режима
python work/src/pipeline.py m2     --data-root work/data/oxford-iiit-pet   # HOG-lite
python work/src/pipeline.py m3     --data-root work/data/oxford-iiit-pet   # SIFT/геометрия
python work/src/pipeline.py m4     --data-root work/data/oxford-iiit-pet   # контрастивный
python work/src/pipeline.py clip   --data-root work/data/oxford-iiit-pet   # CLIP zero-shot
python work/src/pipeline.py m5     --data-root work/data/oxford-iiit-pet   # LR-ASPP
python work/src/pipeline.py m6                                                   # attention
python work/src/pipeline.py matrix --data-root work/data/oxford-iiit-pet   # 5 воздействий (CNN)
python work/src/pipeline.py atlas  --data-root work/data/oxford-iiit-pet   # 5 представлений × 5 воздействий
python work/src/pipeline.py m9     --data-root work/data/oxford-iiit-pet   # compact-версия (exploratory, 5 seed)
python work/src/pipeline.py gen2d  --gan-updates 500 --ddpm-updates 1000   # GAN/DDPM
python work/src/make_figures.py    --data-root work/data/oxford-iiit-pet   # все панели/кривые
python work/src/pipeline.py smoke  --data-root work/data/oxford-iiit-pet   # интерфейс → JSON
python work/src/check_artifacts.py                                             # финальная сверка
```

`check_artifacts.py` проверяет согласованность артефактов `work/results/` (этапы M0–M8 и
exploratory-`m9`) и, если каталог существует, дополнительно сверяет confirmatory-версию
`work/results_confirmatory/M9/` с `work/configs/M9.json` (seeds/epochs/manifest_sha256) и
пересчитывает её `check_m9`. Это разделяет две версии M9 (v1 exploratory — 5 seeds, compact;
v2 confirmatory — 7 seeds, standard) и не даёт им ошибочно сравниваться друг с другом.

### Подтверждающий M9 v2 (confirmatory, standard, 7 seeds)

Устаревший `m9` выше — exploratory-запись. Авторитетная проверка заморожена в
`work/reports/M9_PREREGISTRATION_v2.md` и `M9_FREEZE.sha256` (тег `m9-prereg-freeze` пушится до
запуска). Запуск на замороженном `standard`-манифесте пишет в отдельный каталог `work/results_confirmatory`:

```bash
python starter/make_manifest.py --data-root work/data/oxford-iiit-pet \
    --mode standard --out work/manifests/manifest_standard.csv
python work/src/pipeline.py m0 --data-root work/data/oxford-iiit-pet \
    --manifest work/manifests/manifest_standard.csv --results-dir work/results_confirmatory
python work/src/pipeline.py m9 --data-root work/data/oxford-iiit-pet \
    --manifest work/manifests/manifest_standard.csv --results-dir work/results_confirmatory \
    --seeds 17 29 43 53 61 71 83 --prereg-id M9-v2-standard-7seed
python work/src/check_confirmatory.py
python work/src/freeze_manifest.py --verify      # файлы не менялись с момента заморозки
```

Результаты уже посчитаны и лежат в `work/results/` (см. `atlas.csv`, `M*/`). Визуальные
артефакты — в `work/results/figures/`: `m1_curves`, `m2_sobel_canny`, `m3_matches`,
`m4_clip_heatmap`, `m5_panels`, `m5_equivariance`, `m6_stft`, `m7_reconstruction`,
`m7_prior_samples`, `m7_interpolations`, `m7m8_gen2d_scatter`, `m8_spectra`, `m8_ddpm_trajectories`,
`atlas_representations`, `atlas_matrix` (5×5 на matched n=20), `robustness_matrix`, `m9_effects`.
CLIP читается из локального кэша (`local_files_only`), потому что SSL к HuggingFace на этой машине
нестабилен; веса предварительно скачиваются `huggingface_hub`.

## Фактические результаты (compact, validation)

| Представление | balanced accuracy | примечание |
|---|---|---|
| constant / pixels16 | 0.25 / 0.35 | контроль и baseline |
| HOG-lite | 0.475 | признак 1764 |
| supervised CNN | 0.225 | 10 эпох, уровень константы (overfit-8 = 1.0) |
| contrastive CNN | 0.35 (поиск 0.305) | медиана 7 seed, коллапса нет |
| CLIP zero-shot | 0.95 val / 0.975 test | шаблон по validation; поиск 0.86 / 0.8475 |

Локализация LR-ASPP: foreground IoU 0.910 val / 0.925 test, AP@0.5 0.945 val (baseline 0.27).
Геометрия SIFT (validation-eval, ratio=0.6 выбран на train-стенде): inliers 0.56 → 0.997 → 1.0
(nearest → ratio → ratio+RANSAC). M9 v2 (confirmatory, `standard`, seeds 17/29/43/53/61/71/83, по
40 эпох, 14 запусков, общий eligible-набор 148 из 160): эффект сдвиг-аугментации **+0.10 п.п.**,
95% CI [−1.53, +1.81]; на clean −0.76 п.п., CI [−2.40, +0.87]; на полном test (чувствительность)
−0.27 п.п., CI [−1.88, +1.25]; непрерывная метрика (вероятность истинного класса) ≈ 0. Знаки по
seeds не согласованы. По заранее объявленному правилу — **«точности недостаточно»**: прирост
≥ 5 п.п. не подтверждается, эффект неотличим от нуля. Полная матрица 5 представлений × 5
воздействий — `work/results/matrix/atlas_robustness.json` и `atlas_representations.csv` (широкие
таблицы, n=40); тепловая карта `atlas_matrix.png` — на общем CLIP-matched подмножестве (5 фото на
класс, n=20, `matrix/atlas_clip_matched.json`) для всех методов; wide и matched значения не
смешивать.

## Демонстрационный прогон без скачивания

```bash
python work/src/pipeline.py demo
```

Строит синтетический набор в `work/data/synthetic-pet`, гоняет M0/M1/M2/M4 и 2D-стенд. Это проверка связности кода, **не** результат на Pet: числа на искусственных признаках не сравнивать с настоящими.

## Проверки и допущения

- Все учебные функции проверены на простых массивах (`work/tests/`), а не только сравнением с библиотекой.
- Воздействия детерминированы: seed считается из `image_id`, вида и уровня, повтор даёт те же варианты.
- `source_id == image_id`; один `source_id` — одно независимое фото; при сериях близких кадров нужен cluster bootstrap.
- Test не трогается до фиксации протокола M9. Финальный анализ — confirmatory M9 v2: предрегистрация
  и `standard`-манифест заморожены коммитом `749e015` + тегом `m9-prereg-freeze` до открытия test;
  результат и вердикт — в `work/results_confirmatory/M9/final_report.json`, `M9_v2_RESULTS.md` и отчёте.

## Ограничения среды

На машине с Python 3.15 `opencv-python` ставится штатно; для `scikit-image` используйте предрелиз
`python -m pip install --pre scikit-image` (проверено на `0.27.0rc1`). M3 (SIFT/RANSAC/Canny)
импортирует `cv2` лениво, поэтому OpenCV должен быть установлен, иначе запускайте M3 в отдельной
среде или Colab. `numpy`, Pillow, scikit-learn и torch здесь работают. Зафиксированные версии
окружения — `requirements-resolved.txt`.
