import numpy as np


class EMASmoother:
    """s_t = alpha * x_t + (1 - alpha) * s_{t-1}; first frame passes through."""

    def __init__(self, alpha: float):
        self.alpha, self.state = alpha, None

    def update(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        self.state = x.copy() if self.state is None else self.alpha * x + (1 - self.alpha) * self.state
        return self.state

    def reset(self) -> None:
        self.state = None
