"""Small scene tracker and one-step reinforcement learning for transfer heights."""

from dataclasses import dataclass
from math import dist
from random import Random


@dataclass
class Track:
    xy: tuple[float, float]
    velocity: tuple[float, float] = (0.0, 0.0)
    missed: int = 0


class Tracker:
    """Constant-velocity prediction with gated one-to-one nearest matches."""

    def __init__(self, gate: float = 0.025, max_age: int = 2):
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.gate = gate
        self.max_age = max_age

    def update(self, observations: list[tuple[float, float]]) -> list[int]:
        ids = [0] * len(observations)
        pairs = []
        for key, t in self.tracks.items():
            predicted = tuple(x + v * (t.missed + 1) for x, v in zip(t.xy, t.velocity, strict=True))
            pairs.extend((dist(predicted, p), key, i) for i, p in enumerate(observations))
        used = set()
        for gap, key, i in sorted(pairs):
            if gap > self.gate or ids[i] or key in used:
                continue
            prev = self.tracks[key]
            x, y = observations[i]
            n = prev.missed + 1
            self.tracks[key] = Track((x, y), ((x - prev.xy[0]) / n, (y - prev.xy[1]) / n))
            used.add(key)
            ids[i] = key
        for key in list(self.tracks):
            if key not in used:
                self.tracks[key].missed += 1
                if self.tracks[key].missed > self.max_age:
                    del self.tracks[key]
        for i, p in enumerate(observations):
            if not ids[i]:
                ids[i] = self.next_id
                self.tracks[self.next_id] = Track(p)
                self.next_id += 1
        return ids


HEIGHTS = (0.235, 0.315, 0.405)


class Policy:
    """Epsilon-greedy contextual bandit. Each episode is one complete grasp attempt."""

    def __init__(self, seed: int):
        self.rng = Random(seed)
        self.q: dict[int, list[float]] = {}
        self.visits: dict[int, list[int]] = {}

    def rank(self, state: int) -> list[int]:
        values = self.q.setdefault(state, [0.0] * len(HEIGHTS))
        return sorted(range(len(HEIGHTS)), key=lambda a: -values[a])

    def explore(self, state: int) -> int:
        counts = self.visits.setdefault(state, [0] * len(HEIGHTS))
        if 0 in counts:
            return counts.index(0)
        return self.rng.randrange(len(HEIGHTS)) if self.rng.random() < 0.25 else self.rank(state)[0]

    def learn(self, state: int, action: int, success: bool) -> float:
        reward = 1.0 - HEIGHTS[action] if success else -1.0
        self.visits[state][action] += 1
        self.q.setdefault(state, [0.0] * len(HEIGHTS))
        self.q[state][action] += (reward - self.q[state][action]) / self.visits[state][action]
        return reward
