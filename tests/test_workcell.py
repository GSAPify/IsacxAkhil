from isaacx.workcell import HEIGHTS, Policy, Tracker


def test_trajectory_order_and_dropout():
    tracker = Tracker(gate=0.1)
    assert tracker.update([(0.0, 0.0), (0.3, 0.0)]) == [1, 2]
    assert tracker.update([(0.25, 0.0), (0.05, 0.0)]) == [2, 1]
    assert tracker.update([(0.2, 0.0)]) == [2]
    assert tracker.update([(0.14, 0.0), (0.16, 0.0)]) in ([1, 2], [2, 1])
    assert tracker.update([(0.1, 0.0), (0.2, 0.0)]) == [2, 1]
    tracker.update([])
    tracker.update([])
    tracker.update([])
    assert tracker.update([(0.1, 0.0)]) == [3]


def test_gated_detection_is_not_assigned_twice():
    tracker = Tracker()
    tracker.update([(0.0, 0.0)])
    assert tracker.update([(0.01, 0.0), (0.02, 0.0), (0.5, 0.0)]) == [1, 2, 3]


def test_policy_learns_clearance_cost_tradeoff():
    agent = Policy(1)
    for state in range(3):
        for _ in range(10):
            choice = agent.explore(state)
            agent.learn(state, choice, HEIGHTS[choice] >= HEIGHTS[state])
        assert agent.rank(state)[0] == state
