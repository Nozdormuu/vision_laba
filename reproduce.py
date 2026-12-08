import argparse
import json
import os
import ssl
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data"
DATA_ROOT_DEFAULT = ROOT / "work" / "data" / "oxford-iiit-pet"
MANIFEST = ROOT / "work" / "manifests" / "manifest.csv"
PY = sys.executable


REQUIRED = {
    "numpy": "numpy",
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "cv2": "opencv-python-headless",
    "skimage": "scikit-image",
    "torch": "torch",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "matplotlib": "matplotlib",
}


def _missing_packages():
    import importlib
    missing = []
    for module, pip_name in REQUIRED.items():
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(pip_name)
    return missing


def check_deps(install):
    missing = _missing_packages()
    if not missing:
        print("[deps] все зависимости на месте")
        return True
    print(f"[deps] не хватает: {', '.join(missing)}")
    if not install:
        print("[deps] запусти с --install, чтобы доустановить, или поставь вручную:")
        print("       " + PY + " -m pip install " + " ".join(missing))
        return False
    print("[deps] устанавливаю...")
    try:
        subprocess.run([PY, "-m", "pip", "install", "--quiet", *missing], check=True)
    except subprocess.CalledProcessError:
        # On a very new Python a stable wheel may not exist yet (e.g. scikit-image
        # cp315); retry allowing pre-releases, which usually ship the missing wheel.
        print("[deps] стабильной сборки нет, пробую с --pre (предрелизные колёса)...")
        try:
            subprocess.run([PY, "-m", "pip", "install", "--pre", "--quiet", *missing],
                           check=True)
        except subprocess.CalledProcessError:
            print("[deps] не удалось установить автоустановкой; поставь вручную "
                  "или используй Python 3.12 (см. README)")
    still = _missing_packages()
    if still:
        print(f"[deps] всё ещё не хватает: {still}")
        print("[deps] подсказка: для Python 3.15 поставь предрелиз "
              "`pip install --pre scikit-image` или окружение из starter/requirements.txt")
        return False
    print("[deps] готово")
    return True


def set_ssl_env():
    try:
        import certifi
        for v in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            os.environ.setdefault(v, certifi.where())
    except ImportError:
        pass


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _download_once(url, dest, context):
    """Download url into dest (resuming a .part file if present). True on success."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    existing = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "vision-lab/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60, context=context)
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            # stale/oversized .part — restart from scratch
            exc.close()
            tmp.unlink(missing_ok=True)
            existing = 0
            headers.pop("Range", None)
            req = urllib.request.Request(url, headers=headers)
            resp = urllib.request.urlopen(req, timeout=60, context=context)
        else:
            exc.close()
            raise
    with resp:
        resuming = existing and resp.status == 206
        if existing and resp.status == 200:
            existing = 0  # server ignored Range, start over
            tmp.unlink(missing_ok=True)
        total = int(resp.headers.get("Content-Length", 0)) + (existing if resuming else 0)
        got = existing
        mode = "ab" if resuming else "wb"
        with open(tmp, mode) as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total:
                    pct = got * 100 // total
                    sys.stdout.write(f"\r[data] {pct:3d}% ({got >> 20} МБ)")
                    sys.stdout.flush()
        print()
        if total and got < total:
            raise IOError(f"недокачано {total - got} байт")
    tmp.replace(dest)
    return True


def _is_network_error(exc):
    """Heuristic: is this failure caused by no network/egress (not a code bug)?"""
    text = f"{type(exc).__name__}: {exc}".lower()
    reasons = getattr(exc, "reason", None)
    if reasons is not None:
        text += " " + str(reasons).lower()
    markers = (
        "connection refused", "connectionrefused", "connection reset",
        "name or service not known", "nodename nor servname", "temporary failure in name resolution",
        "getaddrinfo", "errno 111", "errno 110", "errno -2", "errno -3",
        "network is unreachable", "no route to host", "timed out", "timeout",
        "certificate", "ssl", "urlopen error",
    )
    return any(m in text for m in markers)


def _network_help(url):
    print("[data] ПОХОЖЕ, НЕТ СЕТИ ДО ИСТОЧНИКА ДАННЫХ — это среда, а не баг кода.")
    print(f"[data]   не удаётся достучаться до: {url}")
    print("[data]   частые причины в Docker: нет egress к www.robots.ox.ac.uk /")
    print("[data]   huggingface.co, неверный HTTP(S)_PROXY (127.0.0.1 указывает на")
    print("[data]   сам контейнер), сломанный DNS.")
    print("[data]   варианты:")
    print("[data]   1) уже скачать датасет на хосте и смонтировать его:")
    print("[data]        docker run -v \"$PWD/work/data:/app/work/data\" ... vision-lab")
    print("[data]   2) прокинуть кэш весов: -v vision-lab-models:/app/.cache")
    print("[data]   3) открыть egress к www.robots.ox.ac.uk и huggingface.co,")
    print("[data]      либо задать корректный прокси хоста (не 127.0.0.1):")
    print("[data]        docker run -e HTTPS_PROXY=http://<host-ip>:<port> ...")
    print("[data]   4) юнит-тесты сети НЕ требуют: python -m pytest starter/tests work/tests -v")


def _download(url, dest, attempts=5):
    print(f"[data] качаю {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    context = _ssl_context()
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return _download_once(url, dest, context)
        except (urllib.error.URLError, IOError, ssl.SSLError, TimeoutError) as exc:
            last_exc = exc
            wait = min(30, 2 ** (attempt - 1))
            print(f"[data] попытка {attempt}/{attempts} не удалась "
                  f"({type(exc).__name__}: {exc}); повтор через {wait} с")
            time.sleep(wait)
    if _is_network_error(last_exc):
        _network_help(url)
    raise RuntimeError(f"не удалось скачать {url} за {attempts} попыток") from last_exc


def _archive_ok(archive):
    """Cheap integrity check: tar.gz readable and non-empty."""
    if not archive.exists() or archive.stat().st_size == 0:
        return False
    try:
        with tarfile.open(archive) as tar:
            return tar.next() is not None
    except (tarfile.TarError, OSError, EOFError):
        return False


def _extract(archive, into):
    print(f"[data] распаковываю {archive.name}")
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(into, filter="data")
        except TypeError:  # Python < 3.12 without the extraction filter
            tar.extractall(into)
    for junk in into.rglob("._*"):
        try:
            junk.unlink()
        except OSError:
            pass


def _looks_complete(data_root):
    images = data_root / "images"
    trimaps = data_root / "annotations" / "trimaps"
    trainval = data_root / "annotations" / "trainval.txt"
    return (images.is_dir() and trimaps.is_dir() and trainval.is_file()
            and any(images.glob("*.jpg")) and any(trimaps.glob("*.png")))


def ensure_data(data_root, skip):
    if _looks_complete(data_root):
        print(f"[data] датасет уже на месте: {data_root}")
        return True
    if skip:
        print("[data] --skip-data, но датасета нет — дальше не пойду")
        return False
    data_root.mkdir(parents=True, exist_ok=True)
    for name in ("annotations.tar.gz", "images.tar.gz"):
        archive = data_root / name
        if not _archive_ok(archive):
            if archive.exists():
                print(f"[data] архив {name} повреждён или неполный — перекачиваю")
                archive.unlink()
            _download(f"{DATA_URL}/{name}", archive)
        if not _archive_ok(archive):
            print(f"[data] архив {name} не читается после загрузки — дальнейшее невозможно")
            return False
    for archive in (data_root / "annotations.tar.gz", data_root / "images.tar.gz"):
        if not _looks_complete(data_root):
            _extract(archive, data_root)
    ok = _looks_complete(data_root)
    print(f"[data] {'готово' if ok else 'не удалось подготовить датасет'}")
    return ok


def run(cmd, label):
    print(f"[{label}] {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=ROOT, env=os.environ.copy())
    if result.returncode != 0:
        print(f"[{label}] КОД {result.returncode} — остановка")
        return False
    return True


def build_manifest(data_root, mode):
    target = ROOT / "starter" / "make_manifest.py"
    return run([PY, str(target), "--data-root", str(data_root),
                "--mode", mode, "--out", str(MANIFEST)], "manifest")


def run_all(data_root, mode, only):
    steps = [
        ("baseline", [PY, str(ROOT / "starter" / "baseline.py"),
                      "--data-root", str(data_root), "--manifest", str(MANIFEST),
                      "--out", str(ROOT / "work" / "results" / "baseline")]),
        ("m0", [PY, "work/src/pipeline.py", "m0", "--data-root", str(data_root)]),
        ("m1", [PY, "work/src/pipeline.py", "m1", "--data-root", str(data_root),
                "--epochs", "10"]),
        ("m2", [PY, "work/src/pipeline.py", "m2", "--data-root", str(data_root)]),
        ("m3", [PY, "work/src/pipeline.py", "m3", "--data-root", str(data_root)]),
        ("m4", [PY, "work/src/pipeline.py", "m4", "--data-root", str(data_root),
                "--epochs", "10"]),
        ("clip", [PY, "work/src/pipeline.py", "clip", "--data-root", str(data_root)]),
        ("m5", [PY, "work/src/pipeline.py", "m5", "--data-root", str(data_root)]),
        ("m6", [PY, "work/src/pipeline.py", "m6"]),
        ("matrix", [PY, "work/src/pipeline.py", "matrix", "--data-root", str(data_root)]),
        ("atlas", [PY, "work/src/pipeline.py", "atlas", "--data-root", str(data_root)]),
        ("m9", [PY, "work/src/pipeline.py", "m9", "--data-root", str(data_root)]),
        ("gen2d", [PY, "work/src/pipeline.py", "gen2d",
                   "--gan-updates", "500", "--ddpm-updates", "1000"]),
        ("figures", [PY, "work/src/make_figures.py", "--data-root", str(data_root)]),
        ("smoke", [PY, "work/src/pipeline.py", "smoke", "--data-root", str(data_root)]),
        ("check", [PY, "work/src/check_artifacts.py"]),
    ]
    if only:
        steps = [s for s in steps if s[0] in only]
    done = []
    ok = True
    for label, cmd in steps:
        if label == "clip" and not _ensure_clip():
            print("[clip] веса недоступны — этап обязательный, фиксирую сбой прогона")
            ok = False
            continue
        if not run(cmd, label):
            if label == "clip":
                print("[clip] этап обязательный — фиксирую сбой прогона, остальное не трогаю")
                ok = False
                continue
            return done, False
        done.append(label)
    return done, ok


def _ensure_clip(attempts=3):
    model_id = "openai/clip-vit-base-patch32"
    last_exc = None
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"[clip] веса не скачались ({type(exc).__name__})")
        return False
    patterns = ["*.json", "*.txt", "*.safetensors", "*.bin"]
    try:
        snapshot_download(model_id, allow_patterns=patterns, local_files_only=True)
        return True
    except Exception:
        pass
    for attempt in range(1, attempts + 1):
        try:
            snapshot_download(model_id, allow_patterns=patterns)
            return True
        except Exception as exc:
            wait = min(30, 2 ** (attempt - 1))
            print(f"[clip] попытка {attempt}/{attempts} не удалась "
                  f"({type(exc).__name__}); повтор через {wait} с")
            last_exc = exc
            if attempt < attempts:
                time.sleep(wait)
    print("[clip] веса не скачались")
    if last_exc is not None and _is_network_error(last_exc):
        print("[clip] ПОХОЖЕ, НЕТ СЕТИ ДО huggingface.co — это среда, а не баг кода.")
        print("[clip]   смонтируйте кэш весов с хоста: -v vision-lab-models:/app/.cache")
        print("[clip]   или откройте egress к huggingface.co / задайте прокси хоста.")
    return False


def _get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def compare(reference_path, only_steps=None):
    ref = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    R = ROOT / "work" / "results"

    stage_of = {
        "manifest_sha256": "manifest", "manifest_n": "manifest",
        "baseline_bal_acc": "baseline",
        "m1_noaug": "m1", "m1_shiftaug": "m1",
        "m2_hog": "m2", "m2_pixels": "m2",
        "m3_ratio_inliers": "m3",
        "m4_probe": "m4", "m4_search": "m4",
        "clip_val": "clip", "clip_test": "clip",
        "clip_val_search": "clip", "clip_test_search": "clip",
        "m5_iou": "m5", "m5_ap50": "m5", "m5_test_iou": "m5",
        "m6_distill_kl": "m6", "m6_perm_equivariance": "m6",
        "atlas_hog_clean": "atlas", "atlas_clip_clean": "atlas", "atlas_clip_blur_L2": "atlas",
        "m9_effect_pp": "m9", "m9_effect_full_pp": "m9",
        "gen2d_gan_modes": "gen2d", "gen2d_ddpm_modes": "gen2d",
        "gen2d_gan_outside": "gen2d", "gen2d_ddpm_outside": "gen2d",
        "vae_beta0_recon_nll": "figures", "vae_beta1_recon_nll": "figures",
        "pca8_recon_nll": "figures", "m8_noisy_floor": "figures",
    }

    def stage_wanted(stage):
        return only_steps is None or stage in only_steps

    rows = []

    def add(name, got, want, tol):
        if not stage_wanted(stage_of.get(name)):
            return
        if isinstance(want, str) or isinstance(got, str):
            ok = got == want
        else:
            ok = abs(float(got) - float(want)) <= tol
        diff = ""
        if not isinstance(want, str) and not isinstance(got, str):
            diff = abs(float(got) - float(want))
        rows.append({"metric": name, "reproduced": got, "reference": want,
                     "tolerance": tol, "ok": ok, "diff": diff})

    if stage_wanted("manifest"):
        mn = json.loads((ROOT / "work" / "manifests" / "manifest.json").read_text(encoding="utf-8"))
        add("manifest_sha256", mn["manifest_sha256"], ref["manifest_sha256"], "exact")
        add("manifest_n", mn["n"], ref["manifest_n"], 0)

    if stage_wanted("baseline"):
        base = json.loads((R / "baseline" / "summary.json").read_text(encoding="utf-8"))
        add("baseline_bal_acc", base["balanced_accuracy"], ref["baseline_balanced_accuracy"], 0.02)

    if stage_wanted("m1"):
        m1 = json.loads((R / "M1" / "cnn_report.json").read_text(encoding="utf-8"))
        add("m1_noaug", m1["no_augmentation"]["val_balanced_accuracy"], ref["m1_noaug"], 0.10)
        add("m1_shiftaug", m1["shift_augmentation"]["val_balanced_accuracy"], ref["m1_shiftaug"], 0.10)

    if stage_wanted("m2"):
        m2 = json.loads((R / "M2" / "hog_report.json").read_text(encoding="utf-8"))
        add("m2_hog", m2["hog_lite"]["val_balanced_accuracy"], ref["m2_hog"], 0.02)
        add("m2_pixels", m2["pixels"]["val_balanced_accuracy"], ref["m2_pixels"], 0.02)

    if stage_wanted("m3"):
        m3 = json.loads((R / "M3" / "geometry_report.json").read_text(encoding="utf-8"))
        m3_rows = m3.get("validation_eval", m3.get("per_method", []))
        ratio = [m for m in m3_rows if m["method"] == "ratio"][0]["mean_inlier_frac"]
        add("m3_ratio_inliers", ratio, ref["m3_ratio_inliers"], 0.02)

    if stage_wanted("m4"):
        m4 = json.loads((R / "M4" / "contrastive_report.json").read_text(encoding="utf-8"))
        probe_val = m4.get("probe_balanced_accuracy_median",
                           m4.get("contrastive_probe_balanced_accuracy"))
        search_val = m4.get("retrieval_precision@5_median",
                            m4.get("retrieval_macro_precision@5"))
        add("m4_probe", probe_val, ref["m4_probe"], 0.08)
        add("m4_search", search_val, ref["m4_search"], 0.06)

    if stage_wanted("clip"):
        clip_path = R / "M4" / "clip_report.json"
        if clip_path.exists():
            c = json.loads(clip_path.read_text(encoding="utf-8"))
            add("clip_val", c["val_balanced_accuracy"], ref["clip_val"], 0.02)
            add("clip_test", c["test_balanced_accuracy"], ref["clip_test"], 0.02)
            if "clip_val_search" in ref:
                add("clip_val_search", c["val_macro_precision@5"], ref["clip_val_search"], 0.02)
                add("clip_test_search", c["test_macro_precision@5"], ref["clip_test_search"], 0.02)

    if stage_wanted("m5"):
        m5 = json.loads((R / "M5" / "localization_report.json").read_text(encoding="utf-8"))
        add("m5_iou", m5["mean_foreground_iou"], ref["m5_iou"], 0.03)
        add("m5_ap50", m5["ap50_pred"], ref["m5_ap50"], 0.03)
        if "m5_test_iou" in ref:
            add("m5_test_iou", m5["splits"]["test"]["mean_foreground_iou"], ref["m5_test_iou"], 0.03)

    if stage_wanted("m6"):
        m6_path = R / "M6" / "attention_report.json"
        if m6_path.exists() and ("m6_distill_kl" in ref):
            m6 = json.loads(m6_path.read_text(encoding="utf-8"))
            add("m6_distill_kl", m6["distill_kl"], ref["m6_distill_kl"], 0.01)
            add("m6_perm_equivariance", m6["permutation_equivariance_max_abs"],
                ref["m6_perm_equivariance"], 1e-9)

    if stage_wanted("atlas"):
        atlas_path = R / "matrix" / "atlas_robustness.json"
        if atlas_path.exists() and ("atlas_hog_clean" in ref):
            at = json.loads(atlas_path.read_text(encoding="utf-8"))
            add("atlas_hog_clean", at["hog-lite"]["clean"], ref["atlas_hog_clean"], 0.02)
            add("atlas_clip_clean", at["clip-zero-shot"]["clean"], ref["atlas_clip_clean"], 0.02)
            add("atlas_clip_blur_L2", at["clip-zero-shot"]["blur_L2"], ref["atlas_clip_blur_L2"], 0.05)

    if stage_wanted("m9"):
        m9 = json.loads((R / "M9" / "final_report.json").read_text(encoding="utf-8"))
        m9_int = m9.get("paired_interval_distorted", m9.get("paired_interval"))
        add("m9_effect_pp", m9_int["effect"] * 100, ref["m9_effect_pp"], 12.0)
        if "m9_effect_full_pp" in ref:
            add("m9_effect_full_pp", m9["paired_interval_distorted_full"]["effect"] * 100,
                ref["m9_effect_full_pp"], 12.0)

    if stage_wanted("gen2d"):
        g2 = json.loads((R / "M7M8" / "gen2d_report.json").read_text(encoding="utf-8"))
        add("gen2d_gan_modes", g2["gan"]["modes_covered"], ref["gen2d_gan_modes"], 0)
        add("gen2d_ddpm_modes", g2["ddpm"]["modes_covered"], ref["gen2d_ddpm_modes"], 0)
        if "gen2d_gan_outside" in ref:
            add("gen2d_gan_outside", g2["gan"]["outside_fraction"], ref["gen2d_gan_outside"], 0.02)
            add("gen2d_ddpm_outside", g2["ddpm"]["outside_fraction"], ref["gen2d_ddpm_outside"], 0.02)

    if stage_wanted("figures") and "vae_beta0_recon_nll" in ref:
        vae = json.loads((R / "M7M8" / "vae_pca_report.json").read_text(encoding="utf-8"))
        add("vae_beta0_recon_nll", vae["vae_beta0_recon_nll"], ref["vae_beta0_recon_nll"], 0.05)
        add("vae_beta1_recon_nll", vae["vae_beta1_recon_nll"], ref["vae_beta1_recon_nll"], 0.05)
        add("pca8_recon_nll", vae["pca8_recon_nll"], ref["pca8_recon_nll"], 0.01)
        spectra = json.loads((R / "M7M8" / "m8_spectra_report.json").read_text(encoding="utf-8"))
        add("m8_noisy_floor", spectra["sinusoids"]["noisy_floor_median"], ref["m8_noisy_floor"], 0.0001)
    return rows


def print_table(rows):
    print("\n=== Сверка с эталоном ===")
    if not rows:
        print("(нечего сверять — шаги сравнения не запускались)")
        return True
    all_ok = True
    for r in rows:
        all_ok = all_ok and r["ok"]
        got = r["reproduced"]; want = r["reference"]
        g = got if isinstance(got, str) else f"{got:.4f}"
        w = want if isinstance(want, str) else f"{want:.4f}"
        d = r["diff"]
        ds = f"{d:.4f}" if isinstance(d, float) else ""
        print(f"{r['metric']:22s} {g:>12s} {w:>12s} {ds:>8s}  {'OK' if r['ok'] else 'FAIL'}")
    print("=== " + ("ВСЁ СОВПАЛО" if all_ok else "ЕСТЬ РАСХОЖДЕНИЯ") + " ===\n")
    return all_ok


def main():
    p = argparse.ArgumentParser(description="Независимое воспроизведение Vision Lab")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    p.add_argument("--mode", default="compact", choices=("compact", "standard"))
    p.add_argument("--install", action="store_true", help="доустановить недостающие пакеты")
    p.add_argument("--skip-data", action="store_true", help="не скачивать датасет")
    p.add_argument("--only", nargs="*", default=None,
                   help="выполнить только эти шаги (names: baseline m0 m1 ... figures smoke check)")
    p.add_argument("--skip-compare", action="store_true")
    p.add_argument("--strict", action="store_true", help="код 1 при расхождениях")
    args = p.parse_args()

    set_ssl_env()
    print(f"[env] python {sys.version.split()[0]}  root={ROOT}")

    if not check_deps(args.install):
        print("\nОстановился на зависимостях. Можно поставить окружение из starter/requirements.txt.")
        return 2

    if not ensure_data(args.data_root, args.skip_data):
        return 2

    if not build_manifest(args.data_root, args.mode):
        return 2

    done, ok = run_all(args.data_root, args.mode, args.only)
    print(f"[run] выполнено шагов: {len(done)}")

    rows = []
    compare_ok = True
    if not args.skip_compare and (ROOT / "work" / "reports" / "reference_results.json").exists():
        compare_steps = None
        if args.only:
            compare_steps = set(args.only) | {"manifest"}
        rows = compare(ROOT / "work" / "reports" / "reference_results.json", compare_steps)
        compare_ok = print_table(rows)
    all_ok = bool(ok) and bool(compare_ok)

    report = {
        "data_root": str(args.data_root), "mode": args.mode,
        "steps_done": done, "compare": rows,
        "all_ok": bool(all_ok),
        "note": "детерминированные метрики ждём точно, обучаемые — в допуске; "
                "побитовой идентичности на другой машине не обещаем",
    }
    out = ROOT / "work" / "results" / "reproduction_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[report] {out}")

    if args.strict and not all_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
