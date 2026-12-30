# OpenHands baseline run

- Model: LSTM (4 layers, bidirectional, hidden size 128, attention) on 27 MediaPipe pose points
- Checkpoint: epoch=294-step=63719.ckpt (OpenHands include/lstm release)
- Training by us: none. The released checkpoint was only evaluated
- Test set: full INCLUDE test split (test_include.csv), not INCLUDE-50
- Command: python run_infer.py (uses config.yaml in this folder; edit its paths first)
- Result: 50.86% test accuracy
- Paper (published ACL 2022 version): 86.3% for LSTM on INCLUDE
- Why ours is lower: not known yet
- Next checks: library versions, pose data files, class label order, checkpoint loading messages
