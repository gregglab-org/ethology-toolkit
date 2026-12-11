# models

TRACE-net models. Model files are not stored in git.

- `tracenet.pt`: used by `code/tracenet_inference.py` by default.
- **The lab's trained model** is deposited at: *[link]*. Download it here as `tracenet.pt`, or give its path with `MODEL_WEIGHTS`.
- **`code/tracenet_training.py` saves here by default:**
  - `tracenet.pt`: latest, every 5,000 steps;
  - `tracenet_best.pt`: lowest validation loss;
  - `tracenet_loss.png`;
  - `tracenet_sessions.json`: training and validation sessions.

Models trained with this code store their settings with the weights. The lab's original checkpoints hold only weights and optimizer state; they load unchanged (14 keypoints).
