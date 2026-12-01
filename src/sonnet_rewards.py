"""Task rewards for SonnetGPT PPO. The default objective is strict 14-line success."""
import math


def count_lines(poem):
    """Count non-empty lines in a completed poem."""
    return sum(bool(line.strip()) for line in poem.splitlines())


def line_reward(poem, mode='binary', alpha=0.5, binary_weight=0.5):
    """Return the terminal poem reward. Binary mode is 1 only for exactly 14 lines."""
    if not math.isfinite(alpha) or alpha <= 0 or not 0 <= binary_weight <= 1:
        raise ValueError('alpha > 0 and binary_weight in [0, 1] required')
    error = abs(count_lines(poem) - 14)
    binary = float(error == 0)
    soft = math.exp(-alpha * error)
    if mode == 'binary':
        return binary
    if mode == 'soft':
        return soft
    if mode == 'hybrid':
        return binary_weight * binary + (1 - binary_weight) * soft
    raise ValueError(f'Unknown reward: {mode}')
