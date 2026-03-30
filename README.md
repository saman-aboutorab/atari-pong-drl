# Atari Pong — Deep Q-Learning with CNN

Train an agent to play Atari Pong from raw pixels using Deep Q-Learning with a convolutional neural network policy.

## Environment

**ALE/Pong-v5** (Arcade Learning Environment via Gymnasium)
- **State:** Raw game pixels, preprocessed to 84×84 grayscale, stacked 4 frames
- **Actions:** 6 (NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE)
- **Goal:** Beat the opponent AI, score as high as possible
- **Reward:** +1 for scoring a point, −1 for conceding, 0 otherwise
- **Score range:** −21 (worst) to +21 (perfect)

## Architecture

Stable-Baselines3 `CnnPolicy` — standard Atari CNN:
```
Conv2D(32, 8×8, stride=4) → Conv2D(64, 4×4, stride=2) → Conv2D(64, 3×3, stride=1)
→ Flatten → Dense(512) → Q-values
```
Input: 4 stacked 84×84 grayscale frames

## Hyperparameters

| Parameter | Value |
|---|---|
| Algorithm | DQN |
| Learning rate | 2.5e-4 |
| Replay buffer | 100,000 |
| Learning starts | 50,000 steps |
| Batch size | 32 |
| Discount factor (γ) | 0.99 |
| Train frequency | every 4 steps |
| Target update | every 10,000 steps |
| Exploration | ε: 1.0 → 0.10 over first 10% of steps |
| Total timesteps | 1,500,000 |

## Key Techniques
- Raw pixel observations preprocessed via Atari wrappers (grayscale, resize, frame skip)
- Frame stacking (4 frames) to capture motion
- Epsilon-greedy exploration with decay
- Experience replay
- Target network

## Files
| File | Description |
|---|---|
| `pong_dqn.ipynb` | Training, evaluation, and playback notebook |
| `models/dqn_pong_sb3.zip` | Trained model weights (1.5M steps) |

## Setup
```bash
pip install "stable-baselines3[extra]" "gymnasium[atari,accept-rom-license]" "ale-py" "autorom[accept-rom-license]" torch
```

## Usage
Open `pong_dqn.ipynb` and run cells sequentially. To load and evaluate the saved model:
```python
from stable_baselines3 import DQN
model = DQN.load("models/dqn_pong_sb3")
```

## Results
- Mean reward after 1.5M steps: **−3.80 ± 4.79** over 5 evaluation episodes
- Baseline (random agent): ~−20.5
- Human level: ~+9.3
