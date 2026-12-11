"""Step 10b: undo the regression model's squeeze toward the middle (linear rescale fitted on VAL prompts).

The raw model predicts ~2.0 for teacher-1 essays and ~4.3 for teacher-6 essays. We fit
  calibrated = mu_teacher + (raw - mu_raw) * sd_teacher / sd_raw
on validation-prompt essays only, then report raw vs. calibrated QWK/MAE on the unseen test prompts.
The rescale is stored in models/quality_v1/target_norm.json ("calib") and applied by quality.predict.
Usage: python scripts/10b_calibrate_quality.py
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from audit import quality  # noqa: E402
from audit.common import RESULTS, load_config  # noqa: E402

spec = importlib.util.spec_from_file_location("tq", ROOT / "scripts" / "10_train_quality.py")
tq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tq)


def main() -> None:
    d = ROOT / "models" / "quality_v1"
    norm_path = d / "target_norm.json"
    norm = json.load(open(norm_path))
    norm.pop("calib", None)
    json.dump(norm, open(norm_path, "w"))  # predict raw while fitting
    quality._CACHE.clear()
    df = tq.load_persuade(load_config())
    val, test = df[df.split == "val"], df[df.split == "test"]
    raw_val = quality.predict(val.text.tolist(), d, clip=False)
    raw_test = quality.predict(test.text.tolist(), d, clip=False)
    a = float(val.score.std() / raw_val.std())
    b = float(val.score.mean() - a * raw_val.mean())
    cal_test = np.clip(a * raw_test + b, 1, 6)
    y = test.score.values
    res = {"calib": {"a": a, "b": b, "fitted_on": "val prompts", "n_val": len(val)},
           "test_raw_qwk": quality.qwk(y, np.clip(raw_test, 1, 6)),
           "test_raw_mae": float(np.abs(y - np.clip(raw_test, 1, 6)).mean()),
           "test_cal_qwk": quality.qwk(y, cal_test), "test_cal_mae": float(np.abs(y - cal_test).mean()),
           "test_cal_mean_by_teacher": {int(k): float(cal_test[y == k].mean()) for k in sorted(set(y))}}
    norm["calib"] = {"a": a, "b": b}
    json.dump(norm, open(norm_path, "w"))
    info = json.load(open(RESULTS / "tables" / "quality_v1.json"))
    info.update(res)
    json.dump(info, open(RESULTS / "tables" / "quality_v1.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
