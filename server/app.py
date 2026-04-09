from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import build_model
from transforms_infer import get_val_transforms

app = Flask(__name__)
CORS(app)

_device = None
_config = None
_models = None
_transform = None


def _load_config() -> dict:
    cfg_path = os.environ.get("SKIN_LESION_CONFIG", str(ROOT / "configs" / "config.yaml"))
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


def _checkpoint_dir() -> Path:
    d = os.environ.get("SKIN_LESION_CKPT_DIR", str(ROOT / "outputs" / "checkpoints"))
    return Path(d)


def _load_checkpoint_weights(path: Path, model: torch.nn.Module, map_location):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])


def load_ensemble():
    global _device, _config, _models, _transform

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _config = _load_config()
    ckpt_dir = _checkpoint_dir()
    paths = sorted(
        ckpt_dir.glob("best_fold_[0-4].pth"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    if len(paths) != 5:
        raise FileNotFoundError(
            f"Need exactly 5 checkpoints best_fold_0.pth … best_fold_4.pth in {ckpt_dir}, "
            f"found: {[p.name for p in paths]}"
        )

    image_size = _config["data"]["image_size"]
    _transform = get_val_transforms(image_size)

    _models = []
    for p in paths:
        m = build_model(_config).to(_device)
        _load_checkpoint_weights(p, m, _device)
        m.eval()
        _models.append(m)

    print(f"Loaded {len(_models)} models on {_device} from {ckpt_dir}")


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "ok": True,
            "device": str(_device) if _device else None,
            "n_models": len(_models) if _models else 0,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if _models is None or _config is None or _transform is None:
        return jsonify({"error": "Models not loaded"}), 503

    if "image" not in request.files:
        return jsonify({"error": "Missing file field 'image'"}), 400

    file = request.files["image"]
    try:
        pil = Image.open(file.stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Invalid image: {e}"}), 400

    arr = np.array(pil)
    tensor = _transform(image=arr)["image"].unsqueeze(0).to(_device)

    probs_7_list = []
    probs_bin_list = []

    with torch.no_grad():
        for m in _models:
            logits_7, logits_bin = m(tensor)
            probs_7_list.append(torch.softmax(logits_7, dim=1).cpu().numpy())
            probs_bin_list.append(torch.sigmoid(logits_bin).view(-1).cpu().numpy())

    stacked_7 = np.stack(probs_7_list, axis=0)
    stacked_bin = np.stack(probs_bin_list, axis=0)

    mean_7 = stacked_7.mean(axis=0)[0].tolist()
    var_7 = stacked_7.var(axis=0)[0].tolist()
    mean_bin = float(stacked_bin.mean())
    var_bin = float(stacked_bin.var())

    names = _config["class_names"]
    pred_idx = int(np.argmax(mean_7))

    return jsonify(
        {
            "predicted_class": names[pred_idx],
            "predicted_index": pred_idx,
            "probabilities_7": {names[i]: round(mean_7[i], 6) for i in range(len(names))},
            "variance_7": {names[i]: round(var_7[i], 8) for i in range(len(names))},
            "melanoma_probability_mean": round(mean_bin, 6),
            "melanoma_probability_variance": round(var_bin, 8),
            "disclaimer": "Educational / research use only — not a medical device.",
        }
    )


def main():
    load_ensemble()
    port = int(os.environ.get("PORT", "4000"))
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    main()