# models

Trained vision models. Model files are not stored in git.

- `localizer.pt`, `keypoint.pt`: used by `code/inference.py` by default.
- **The lab's trained models** (19 MB and 82 MB) are deposited at: *[link]*. Download them here under these names, or give their paths with `LOCALIZER_WEIGHTS` / `KEYPOINT_WEIGHTS`.
- **The training scripts save here by default:**
  - `<name>.pt`: end of run;
  - `<name>_current.pt`: each epoch;
  - `<name>_best.pt`: lowest validation loss;
  - `<name>_loss.png`;
  - `<name>_test.json`;
  - `split.json`: held-out videos, shared by both models.

Models trained with this code store their crop settings and keypoint names, and inference uses them. The lab's models store neither; for those, inference uses `code/crop_settings.py`, whose defaults are the settings they were trained with.
