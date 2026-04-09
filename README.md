# Skin lesion demo

Small full-stack thing for classifying dermatoscopic images. The model side is trained on HAM10000; inference uses **five folds** (separate checkpoints) and averages their softmax outputs so you get one prediction plus a bit of spread between models.

**Not for real clinical use** — coursework / portfolio vibes only.

## Architecture

**Idea in one line:** browser uploads an image → Flask preprocesses once → the **same tensor** goes through **five** trained copies of the network (one per CV fold) → we average softmax/sigmoid outputs and ship means + variances back as JSON.

`GET /health` is just “did checkpoints load” and CPU vs CUDA — not part of the inference path below.

### Layout (boxes + arrows)

Plain text so it looks the same in any editor / GitHub without Mermaid support:

```
                                   ┌────────────────────────┐
                                   │       WEB CLIENT       │
                                   │   React  +  Vite       │
                                   │   image upload UI      │
                                   └───────────┬────────────┘
                                               │
                                        POST  /predict
                                      (multipart: image)
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     FLASK API  ·  PyTorch on CPU or CUDA                     │
│                                                                              │
│   ┌─────────────────────┐                    ┌─────────────────────┐          │
│   │     /predict        │                    │      /health        │          │
│   │  (inference path)   │                    │  load OK + device   │          │
│   └──────────┬──────────┘                    └─────────────────────┘          │
│              │                                                               │
│   ┌──────────▼──────────────────────────────────────────────────────────┐    │
│   │  PIL open  ->  RGB  ->  Albumentations val  ->  tensor 1x3x380x380   │    │
│   └──────────┬──────────────────────────────────────────────────────────┘    │
└──────────────┼──────────────────────────────────────────────────────────────┘
               │
               │         same tensor, five forwards (deep ensemble)
               │
               ├──────────────┬──────────────┬──────────────┬──────────────┐
               ▼              ▼              ▼              ▼              ▼
        ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
        │ best_    │   │ best_    │   │ best_    │   │ best_    │   │ best_    │
        │ fold_0   │   │ fold_1   │   │ fold_2   │   │ fold_3   │   │ fold_4   │
        │ .pth     │   │ .pth     │   │ .pth     │   │ .pth     │   │ .pth     │
        └────┬─────┘   └────┬─────┘   └────┬─────┘   └────┬─────┘   └────┬─────┘
             │              │              │              │              │
             └──────────────┴──────────────┴──────────────┴──────────────┘
                                           │
                                           ▼
                         ┌──────────────────────┐
                         │   Aggregate (Python) │
                         │  mean + variance on  │
                         │  7-class + melanoma  │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   JSON  ->  browser │
                         │ probs, charts, text  │
                         └──────────────────────┘
```

## Setup

**Layout:** `server/` is the Flask + PyTorch API (`/predict` with multipart field `image`, `/health` for a quick check). `client/skin-lesion-demo/` is the React + Vite UI.

**Checkpoints:** put `best_fold_0.pth` … `best_fold_4.pth` in `server/outputs/checkpoints/`, or set `SKIN_LESION_CKPT_DIR` to a folder that has them. The server won’t start the ensemble without all five.

**Env (optional):**

- `PORT` — API port (default `4000`)
- `SKIN_LESION_CONFIG` — YAML config (default `server/configs/config.yaml`)
- `SKIN_LESION_CKPT_DIR` — checkpoint directory
- `VITE_API_URL` — point the client at the API if not `http://127.0.0.1:4000`

**API:**

```bash
cd server
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

**Client:**

```bash
cd client/skin-lesion-demo
pnpm install   # or npm install
pnpm dev
```

If something breaks, hit `/health` and read the server logs first — usually it’s missing checkpoints or a device mismatch.
