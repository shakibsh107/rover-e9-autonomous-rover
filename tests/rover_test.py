from rover import Rover
import math
import json
import numpy as np
import pytest

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def test_rover_initializes_with_custom_state(monkeypatch):
    # Prevent loading real mission history during this test.
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    obstacles = [
        (5.0, 2.0, 0.5),
        (8.0, 5.0, 0.7)
    ]

    rover = Rover(
        x=2.0,
        y=3.0,
        theta=45.0,
        obstacles=obstacles
    )

    assert rover.x == 2.0
    assert rover.y == 3.0
    assert rover.theta == 45.0

    assert rover.obstacles == obstacles

    assert rover.radius == 0.4
    assert rover.emergency_stop is False

    assert rover.path_x == [2.0]
    assert rover.path_y == [3.0]
    assert rover.path_theta == [45.0]


def test_rover_initializes_with_default_state(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover()

    assert rover.x == 7.0
    assert rover.y == 4.0
    assert rover.theta == 0.0

    assert rover.obstacles == [
        (9.0, 5.0, 0.5),
        (11.0, 7.0, 0.8),
        (8.0, 8.0, 0.6)
    ]

    assert rover.radius == 0.4
    assert rover.emergency_stop is False

def test_rover_initializes_navigation_counters(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover()

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0

    assert rover.successful_movements == 0
    assert rover.failed_movements == 0

    assert rover.total_distance_travelled == 0.0
    assert rover.minimum_obstacle_clearance == float("inf")

def test_rover_initializes_mission_state(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover()

    assert rover.mission_status == "NOT STARTED"

    assert rover.total_missions == 0
    assert rover.completed_missions == 0
    assert rover.failed_missions == 0

    assert rover.mission_history == []

def test_rover_initializes_trajectory_history(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(
        x=5.0,
        y=8.0,
        theta=90.0
    )

    assert len(rover.path_x) == 1
    assert len(rover.path_y) == 1
    assert len(rover.path_theta) == 1

    assert rover.path_x[0] == 5.0
    assert rover.path_y[0] == 8.0
    assert rover.path_theta[0] == 90.0

def test_rover_instances_have_independent_obstacle_lists(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.obstacles.append((15.0, 15.0, 1.0))

    assert (15.0, 15.0, 1.0) in rover_a.obstacles
    assert (15.0, 15.0, 1.0) not in rover_b.obstacles

def test_rover_instances_have_independent_emergency_stops(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.emergency_stop = True

    assert rover_a.emergency_stop is True
    assert rover_b.emergency_stop is False

def test_rover_initializes_empty_candidate_paths(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover()

    assert rover.candidate_paths == {}
    assert rover.last_checked_path == []
    assert rover.selected_direction is None

def test_rover_initializes_lidar_range(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover()

    assert rover.lidar_range == 10.0

def test_rover_initializes_radius(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover()

    assert rover.radius == 0.4
    assert isinstance(rover.radius, float)
    assert rover.radius > 0

def test_rover_accepts_empty_obstacle_list(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(obstacles=[])

    assert rover.obstacles == []
    assert isinstance(rover.obstacles, list)

def test_default_obstacle_lists_are_independent(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    assert rover_a.obstacles == rover_b.obstacles
    assert rover_a.obstacles is not rover_b.obstacles

def test_custom_obstacle_lists_are_independent(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    obstacles_a = [(5.0, 2.0, 0.5)]
    obstacles_b = [(8.0, 5.0, 0.7)]

    rover_a = Rover(obstacles=obstacles_a)
    rover_b = Rover(obstacles=obstacles_b)

    assert rover_a.obstacles == obstacles_a
    assert rover_b.obstacles == obstacles_b

    assert rover_a.obstacles is obstacles_a
    assert rover_b.obstacles is obstacles_b

    assert rover_a.obstacles is not rover_b.obstacles

import pytest


@pytest.mark.parametrize(
    "heading",
    [0.0, 90.0, 180.0, 270.0, 360.0, -90.0, -180.0]
)
def test_rover_preserves_initial_heading(monkeypatch, heading):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(theta=heading)

    assert rover.theta == heading

@pytest.mark.parametrize(
    "x, y",
    [
        (0.0, 0.0),
        (10.0, 15.0),
        (-5.0, 8.0),
        (12.5, -3.5),
        (-10.0, -10.0)
    ]
)
def test_rover_preserves_initial_coordinates(monkeypatch, x, y):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=x, y=y)

    assert rover.x == x
    assert rover.y == y

def test_rover_calls_mission_history_loader(monkeypatch):
    calls = []

    def fake_loader(self):
        calls.append(self)

    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        fake_loader
    )

    rover = Rover()

    assert len(calls) == 1
    assert calls[0] is rover

def test_rover_initializes_attributes_before_loading_history(monkeypatch):
    def fake_loader(self):
        assert self.x == 7.0
        assert self.y == 4.0
        assert self.theta == 0.0

        assert self.mission_history == []
        assert self.total_missions == 0
        assert self.completed_missions == 0
        assert self.failed_missions == 0

    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        fake_loader
    )

    Rover()

def test_rover_initializes_combined_custom_configuration(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    obstacles = [
        (3.0, 4.0, 0.5),
        (9.0, 12.0, 1.0)
    ]

    rover = Rover(
        x=2.5,
        y=6.5,
        theta=135.0,
        obstacles=obstacles
    )

    assert rover.x == 2.5
    assert rover.y == 6.5
    assert rover.theta == 135.0
    assert rover.obstacles is obstacles

    assert rover.path_x == [2.5]
    assert rover.path_y == [6.5]
    assert rover.path_theta == [135.0]

def test_rover_instances_have_independent_mission_status(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.mission_status = "RUNNING"

    assert rover_a.mission_status == "RUNNING"
    assert rover_b.mission_status == "NOT STARTED"

def test_rover_instances_have_independent_mission_counters(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.total_missions = 5
    rover_a.completed_missions = 3
    rover_a.failed_missions = 2

    assert rover_a.total_missions == 5
    assert rover_a.completed_missions == 3
    assert rover_a.failed_missions == 2

    assert rover_b.total_missions == 0
    assert rover_b.completed_missions == 0
    assert rover_b.failed_missions == 0

def test_rover_instances_have_independent_trajectories(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.path_x.append(10.0)
    rover_a.path_y.append(12.0)
    rover_a.path_theta.append(90.0)

    assert rover_a.path_x == [7.0, 10.0]
    assert rover_a.path_y == [4.0, 12.0]
    assert rover_a.path_theta == [0.0, 90.0]

    assert rover_b.path_x == [7.0]
    assert rover_b.path_y == [4.0]
    assert rover_b.path_theta == [0.0]

def test_rover_instances_have_independent_movement_counters(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.navigation_steps = 5
    rover_a.normal_movements = 4
    rover_a.recovery_movements = 1
    rover_a.successful_movements = 4
    rover_a.failed_movements = 1
    rover_a.total_distance_travelled = 12.5

    assert rover_b.navigation_steps == 0
    assert rover_b.normal_movements == 0
    assert rover_b.recovery_movements == 0
    assert rover_b.successful_movements == 0
    assert rover_b.failed_movements == 0
    assert rover_b.total_distance_travelled == 0.0

def test_replacing_obstacle_list_does_not_affect_other_rover(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    original_b_obstacles = rover_b.obstacles.copy()

    rover_a.obstacles = [
        (20.0, 20.0, 2.0)
    ]

    assert rover_a.obstacles == [(20.0, 20.0, 2.0)]
    assert rover_b.obstacles == original_b_obstacles

def test_rover_instances_have_independent_candidate_path_dictionaries(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.candidate_paths["forward"] = {
        "angle": 0,
        "safe": True
    }

    assert "forward" in rover_a.candidate_paths
    assert "forward" not in rover_b.candidate_paths

    assert rover_a.candidate_paths is not rover_b.candidate_paths

def test_rover_instances_have_independent_checked_paths(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.last_checked_path = [
        (7.0, 4.0),
        (8.0, 4.0),
        (9.0, 4.0)
    ]

    assert len(rover_a.last_checked_path) == 3
    assert rover_b.last_checked_path == []

    assert rover_a.last_checked_path is not rover_b.last_checked_path

def test_rover_instances_have_independent_selected_directions(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover_a = Rover()
    rover_b = Rover()

    rover_a.selected_direction = 45.0

    assert rover_a.selected_direction == 45.0
    assert rover_b.selected_direction is None


def test_rover_default_obstacle_configuration(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover()

    expected_obstacles = [
        (9.0, 5.0, 0.5),
        (11.0, 7.0, 0.8),
        (8.0, 8.0, 0.6)
    ]

    assert len(rover.obstacles) == 3
    assert rover.obstacles == expected_obstacles

def test_rover_turn_changes_heading(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(theta=0.0)
    rover.turn(90.0)

    assert rover.theta == 90.0


def test_rover_turn_normalizes_negative_angle(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(theta=0.0)
    rover.turn(-45.0)

    assert rover.theta == 315.0


def test_rover_turn_preserves_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=5.0, y=8.0, theta=0.0)
    rover.turn(90.0)

    assert rover.x == 5.0
    assert rover.y == 8.0


def test_rover_turn_updates_heading_only(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=3.0, y=4.0, theta=30.0)
    rover.turn(60.0)

    assert rover.theta == 90.0
    assert rover.path_x == [3.0]
    assert rover.path_y == [4.0]


def test_rover_turn_preserves_emergency_stop(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover()
    rover.emergency_stop = True

    rover.turn(45.0)

    assert rover.emergency_stop is True

def test_move_forward_changes_x_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=3.0, theta=0.0, obstacles=[])

    rover.move_forward(5.0)

    assert rover.x == pytest.approx(7.0)
    assert rover.y == pytest.approx(3.0)


def test_move_forward_changes_y_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=3.0, theta=90.0, obstacles=[])

    rover.move_forward(4.0)

    assert rover.x == pytest.approx(2.0)
    assert rover.y == pytest.approx(7.0)


def test_move_forward_records_trajectory(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=1.0, y=2.0, theta=0.0, obstacles=[])

    rover.move_forward(3.0)

    assert rover.path_x == [1.0, pytest.approx(4.0)]
    assert rover.path_y == [2.0, pytest.approx(2.0)]
    assert rover.path_theta == [0.0, 0.0]


def test_move_forward_blocked_by_obstacle(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    obstacles = [(3.0, 2.0, 0.5)]

    rover = Rover(
        x=1.0,
        y=2.0,
        theta=0.0,
        obstacles=obstacles
    )

    rover.move_forward(4.0)

    assert rover.x == 1.0
    assert rover.y == 2.0
    assert rover.path_x == [1.0]
    assert rover.path_y == [2.0]


def test_move_forward_blocked_by_emergency_stop(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=1.0, y=2.0, theta=0.0, obstacles=[])
    rover.emergency_stop = True

    rover.move_forward(5.0)

    assert rover.x == 1.0
    assert rover.y == 2.0
    assert rover.path_x == [1.0]
    assert rover.path_y == [2.0]

def test_drive_calculates_distance_from_speed_and_duration(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=0.0, y=0.0, theta=0.0, obstacles=[])

    rover.drive(2.0, 3.0)

    assert rover.x == pytest.approx(6.0)
    assert rover.y == pytest.approx(0.0)


def test_drive_uses_current_heading(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=0.0, y=0.0, theta=90.0, obstacles=[])

    rover.drive(2.0, 2.0)

    assert rover.x == pytest.approx(0.0, abs=1e-10)
    assert rover.y == pytest.approx(4.0)


def test_drive_records_successful_movement(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=1.0, y=1.0, obstacles=[])

    rover.drive(3.0, 2.0)

    assert len(rover.path_x) == 2
    assert len(rover.path_y) == 2


def test_drive_does_not_move_during_emergency_stop(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=1.0, y=1.0, obstacles=[])
    rover.emergency_stop = True

    rover.drive(3.0, 2.0)

    assert rover.x == 1.0
    assert rover.y == 1.0
    assert rover.path_x == [1.0]
    assert rover.path_y == [1.0]


def test_drive_does_not_move_through_obstacle(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        x=1.0,
        y=1.0,
        theta=0.0,
        obstacles=[(3.0, 1.0, 0.5)]
    )

    rover.drive(2.0, 2.0)

    assert rover.x == 1.0
    assert rover.y == 1.0
    assert rover.path_x == [1.0]

def test_rotate_changes_heading(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(theta=0.0)

    rover.rotate(15.0, 2.0)

    assert rover.theta == 30.0


def test_rotate_accepts_negative_angular_velocity(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(theta=10.0)

    rover.rotate(-5.0, 4.0)

    assert rover.theta == 350.0


def test_rotate_normalizes_heading_after_full_rotation(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(theta=350.0)

    rover.rotate(10.0, 2.0)

    assert rover.theta == 10.0


def test_rotate_preserves_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=5.0, y=8.0, theta=20.0)

    rover.rotate(15.0, 3.0)

    assert rover.x == 5.0
    assert rover.y == 8.0


def test_rotate_preserves_trajectory_history(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=3.0, theta=0.0)

    rover.rotate(30.0, 2.0)

    assert rover.path_x == [2.0]
    assert rover.path_y == [3.0]
    assert rover.path_theta == [0.0]

def test_move_and_rotate_changes_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=0.0, y=0.0, theta=0.0, obstacles=[])

    rover.move_and_rotate(2.0, 0.0, 1.0)

    assert rover.x == pytest.approx(2.0)
    assert rover.y == pytest.approx(0.0)


def test_move_and_rotate_changes_heading(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(theta=0.0, obstacles=[])

    rover.move_and_rotate(0.0, 30.0, 2.0)

    assert rover.theta == pytest.approx(60.0)


def test_move_and_rotate_records_each_simulation_step(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(obstacles=[])

    rover.move_and_rotate(1.0, 10.0, 0.05)

    assert len(rover.path_x) == 6
    assert len(rover.path_y) == 6
    assert len(rover.path_theta) == 6


def test_move_and_rotate_preserves_state_during_emergency_stop(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=3.0, theta=45.0, obstacles=[])
    rover.emergency_stop = True

    rover.move_and_rotate(2.0, 30.0, 1.0)

    assert rover.x == 2.0
    assert rover.y == 3.0
    assert rover.theta == 45.0
    assert rover.path_x == [2.0]
    assert rover.path_y == [3.0]
    assert rover.path_theta == [45.0]


def test_move_and_rotate_stops_before_unsafe_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=1.0, y=1.0, theta=0.0, obstacles=[])

    recovery_called = []

    monkeypatch.setattr(
        rover,
        "check_position_safety",
        lambda x, y: False
    )

    monkeypatch.setattr(
        rover,
        "evaluate_directions",
        lambda distance: recovery_called.append(distance)
    )

    rover.move_and_rotate(1.0, 30.0, 0.1)

    assert rover.x == 1.0
    assert rover.y == 1.0
    assert rover.theta == 0.0

    assert rover.path_x == [1.0]
    assert rover.path_y == [1.0]
    assert rover.path_theta == [0.0]

    assert recovery_called == [1.0]

def test_simulate_motion_changes_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=0.0, y=0.0, theta=0.0, obstacles=[])

    rover.simulate_motion(2.0, 0.0, 1.0, 0.1)

    assert rover.x == pytest.approx(2.0)
    assert rover.y == pytest.approx(0.0)


def test_simulate_motion_changes_heading(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(theta=0.0, obstacles=[])

    rover.simulate_motion(0.0, 30.0, 2.0, 0.1)

    assert rover.theta == pytest.approx(60.0)


def test_simulate_motion_records_each_step(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(obstacles=[])

    rover.simulate_motion(1.0, 10.0, 0.05, 0.01)

    assert len(rover.path_x) == 6
    assert len(rover.path_y) == 6
    assert len(rover.path_theta) == 6


def test_simulate_motion_normalizes_heading(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(theta=350.0, obstacles=[])

    rover.simulate_motion(0.0, 20.0, 1.0, 0.1)

    assert rover.theta == pytest.approx(10.0)


def test_simulate_motion_respects_emergency_stop(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=3.0, theta=45.0, obstacles=[])
    rover.emergency_stop = True

    rover.simulate_motion(2.0, 30.0, 1.0, 0.1)

    assert rover.x == 2.0
    assert rover.y == 3.0
    assert rover.theta == 45.0

    assert rover.path_x == [2.0]
    assert rover.path_y == [3.0]
    assert rover.path_theta == [45.0]

def test_check_path_collision_returns_infinity_without_obstacles(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=0.0, y=0.0, theta=0.0, obstacles=[])

    clearance = rover.check_path_collision(5.0)

    assert clearance == float("inf")


def test_check_path_collision_detects_obstacle_clearance(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        x=0.0,
        y=0.0,
        theta=0.0,
        obstacles=[(3.0, 0.0, 0.5)]
    )

    clearance = rover.check_path_collision(2.0)

    assert clearance == pytest.approx(0.1)


def test_check_path_collision_detects_collision(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        x=0.0,
        y=0.0,
        theta=0.0,
        obstacles=[(1.0, 0.0, 0.5)]
    )

    clearance = rover.check_path_collision(2.0)

    assert clearance < 0.0


def test_check_path_collision_records_31_path_points(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=0.0, y=0.0, theta=0.0, obstacles=[])

    rover.check_path_collision(3.0)

    assert len(rover.last_checked_path) == 31
    assert rover.last_checked_path[0] == pytest.approx((0.0, 0.0))
    assert rover.last_checked_path[-1] == pytest.approx((3.0, 0.0))


def test_check_path_collision_updates_minimum_clearance(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        x=0.0,
        y=0.0,
        theta=0.0,
        obstacles=[(3.0, 0.0, 0.5)]
    )

    clearance = rover.check_path_collision(2.0)

    assert rover.minimum_obstacle_clearance == pytest.approx(clearance)

def test_check_path_collision_works_at_90_degrees(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        x=0.0,
        y=0.0,
        theta=90.0,
        obstacles=[(0.0, 3.0, 0.5)]
    )

    clearance = rover.check_path_collision(2.0)

    assert clearance == pytest.approx(0.1)


def test_check_path_collision_works_at_180_degrees(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        x=3.0,
        y=0.0,
        theta=180.0,
        obstacles=[(0.0, 0.0, 0.5)]
    )

    clearance = rover.check_path_collision(2.0)

    assert clearance == pytest.approx(0.1)


def test_check_path_collision_works_at_270_degrees(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        x=0.0,
        y=3.0,
        theta=270.0,
        obstacles=[(0.0, 0.0, 0.5)]
    )

    clearance = rover.check_path_collision(2.0)

    assert clearance == pytest.approx(0.1)


def test_check_path_collision_preserves_rover_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        x=4.0,
        y=5.0,
        theta=45.0,
        obstacles=[(6.0, 7.0, 0.5)]
    )

    rover.check_path_collision(3.0)

    assert rover.x == 4.0
    assert rover.y == 5.0
    assert rover.theta == 45.0


def test_check_path_collision_resets_previous_checked_path(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=0.0, y=0.0, theta=0.0, obstacles=[])

    rover.check_path_collision(2.0)
    first_path = rover.last_checked_path.copy()

    rover.check_path_collision(4.0)
    second_path = rover.last_checked_path

    assert len(first_path) == 31
    assert len(second_path) == 31
    assert second_path[0] == pytest.approx((0.0, 0.0))
    assert second_path[-1] == pytest.approx((4.0, 0.0))

def test_position_safety_accepts_clear_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(5.0, 5.0, 0.5)]
    )

    assert rover.check_position_safety(0.0, 0.0) is True


def test_position_safety_rejects_collision(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(2.0, 2.0, 0.5)]
    )

    assert rover.check_position_safety(2.0, 2.0) is False


def test_position_safety_rejects_insufficient_clearance(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(3.0, 0.0, 0.5)]
    )

    # Clearance = 1.0 - 0.5 - 0.4 = 0.1 m
    assert rover.check_position_safety(2.0, 0.0) is False


def test_position_safety_accepts_position_above_threshold(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(3.0, 0.0, 0.5)]
    )

    # Clearance = 0.6 m
    assert rover.check_position_safety(1.5, 0.0) is True


def test_position_safety_checks_multiple_obstacles(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[
            (10.0, 10.0, 0.5),
            (1.0, 0.0, 0.5),
            (20.0, 20.0, 1.0)
        ]
    )

    assert rover.check_position_safety(0.0, 0.0) is False

def test_position_safety_rejects_just_inside_threshold(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(3.0, 0.0, 0.5)]
    )

    # Clearance = 0.49 m
    assert rover.check_position_safety(1.61, 0.0) is False


def test_position_safety_accepts_comfortable_clearance(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(5.0, 0.0, 0.5)]
    )

    assert rover.check_position_safety(0.0, 0.0) is True


def test_position_safety_accepts_multiple_safe_obstacles(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[
            (10.0, 10.0, 0.5),
            (-10.0, 5.0, 0.5),
            (5.0, -10.0, 1.0)
        ]
    )

    assert rover.check_position_safety(0.0, 0.0) is True


def test_position_safety_checks_obstacles_behind_rover(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(-1.0, 0.0, 0.5)]
    )

    assert rover.check_position_safety(0.0, 0.0) is False


def test_position_safety_accounts_for_large_obstacle_radius(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(2.0, 0.0, 2.0)]
    )

    assert rover.check_position_safety(0.0, 0.0) is False


def test_position_safety_with_nonzero_rover_coordinates(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(10.0, 10.0, 0.5)]
    )

    assert rover.check_position_safety(2.0, 3.0) is True


def test_position_safety_with_negative_coordinates(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(-2.0, -2.0, 0.5)]
    )

    assert rover.check_position_safety(-2.0, -2.0) is False


def test_position_safety_with_diagonal_obstacle(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(2.0, 2.0, 0.5)]
    )

    # Center distance = sqrt(8), clearance > 0.5 m.
    assert rover.check_position_safety(0.0, 0.0) is True


def test_position_safety_detects_diagonal_collision(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(0.9, 0.9, 0.5)]
    )

    # Center distance = sqrt(1.62) ≈ 1.273 m.
    # Clearance ≈ 1.273 - 0.5 - 0.4 = 0.373 m.
    assert rover.check_position_safety(0.0, 0.0) is False

def test_position_safety_with_empty_obstacle_list(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(obstacles=[])

    assert rover.check_position_safety(0.0, 0.0) is True

def test_footprint_safety_accepts_clear_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(10.0, 10.0, 0.5)]
    )

    assert rover.is_position_footprint_safe(0.0, 0.0) is True


def test_footprint_safety_rejects_obstacle_overlap(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(1.0, 0.0, 0.5)]
    )

    assert rover.is_position_footprint_safe(1.0, 0.0) is False


def test_footprint_safety_rejects_insufficient_margin(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[(1.2, 0.0, 0.5)]
    )

    assert rover.is_position_footprint_safe(0.0, 0.0) is False


def test_footprint_safety_checks_multiple_obstacles(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(
        obstacles=[
            (10.0, 10.0, 0.5),
            (1.0, 0.0, 0.5),
            (20.0, 20.0, 1.0)
        ]
    )

    assert rover.is_position_footprint_safe(0.0, 0.0) is False


def test_footprint_safety_accepts_empty_obstacle_list(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(obstacles=[])

    assert rover.is_position_footprint_safe(0.0, 0.0) is True

def test_path_footprint_safety_accepts_clear_straight_path(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(10.0, 10.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 3, 0) is True


def test_path_footprint_safety_rejects_path_through_obstacle(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(2.0, 0.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 0) is False


def test_path_footprint_safety_rejects_obstacle_near_path(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(2.0, 1.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 0) is False


def test_path_footprint_safety_accepts_distant_diagonal_path(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(10.0, 10.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 4) is True


def test_path_footprint_safety_rejects_diagonal_collision(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(2.0, 2.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 4) is False


def test_path_footprint_safety_accepts_path_with_no_obstacles(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[])

    assert rover.is_path_footprint_safe(0, 0, 5, 5) is True


def test_path_footprint_safety_checks_start_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(0.0, 0.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 0) is False


def test_path_footprint_safety_checks_end_position(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(4.0, 0.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 0) is False


def test_path_footprint_safety_accepts_negative_coordinates(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(-10.0, -10.0, 0.5)])

    assert rover.is_path_footprint_safe(-4, -4, -1, -1) is True


def test_path_footprint_safety_rejects_negative_coordinate_collision(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(-2.0, -2.0, 0.5)])

    assert rover.is_path_footprint_safe(-4, -4, 0, 0) is False


def test_path_footprint_safety_accepts_zero_length_safe_path(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(10.0, 10.0, 0.5)])

    assert rover.is_path_footprint_safe(1, 1, 1, 1) is True


def test_path_footprint_safety_rejects_zero_length_unsafe_path(monkeypatch):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    rover = Rover(obstacles=[(1.0, 1.0, 0.5)])

    assert rover.is_path_footprint_safe(1, 1, 1, 1) is False


def test_path_footprint_safety_accepts_reverse_horizontal_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(10.0, 10.0, 0.5)])

    assert rover.is_path_footprint_safe(5, 0, 0, 0) is True


def test_path_footprint_safety_accepts_vertical_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(10.0, 10.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 0, 5) is True


def test_path_footprint_safety_accepts_reverse_vertical_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(10.0, 10.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 5, 0, 0) is True


def test_path_footprint_safety_rejects_long_path_collision(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(25.0, 0.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 50, 0) is False


def test_path_footprint_safety_accepts_short_clear_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(10.0, 10.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 0.05, 0) is True


def test_path_footprint_safety_rejects_short_unsafe_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(0.05, 0.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 0.1, 0) is False


def test_path_footprint_safety_rejects_obstacle_near_path_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(2.0, 1.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 0) is False


def test_path_footprint_safety_accepts_obstacle_outside_margin(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(2.0, 1.5, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 0) is True


def test_path_footprint_safety_rejects_reverse_path_collision(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(2.0, 0.0, 0.5)])

    assert rover.is_path_footprint_safe(4, 0, 0, 0) is False


def test_path_footprint_safety_rejects_multiple_obstacle_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(
        obstacles=[
            (2.0, 0.0, 0.5),
            (6.0, 0.0, 0.5),
            (10.0, 10.0, 0.5)
        ]
    )

    assert rover.is_path_footprint_safe(0, 0, 8, 0) is False


def test_path_footprint_safety_rejects_diagonal_near_obstacle(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(2.0, 1.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 4, 4) is False


def test_path_footprint_safety_accepts_long_diagonal_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(20.0, 0.0, 0.5)])

    assert rover.is_path_footprint_safe(0, 0, 10, 10) is True


def test_unified_path_safety_accepts_fully_safe_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: True)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: True)

    assert rover.is_path_fully_safe(0, 0, 5, 5) is True


def test_unified_path_safety_accepts_safe_horizontal_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: True)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: True)

    assert rover.is_path_fully_safe(0, 0, 5, 0) is True


def test_unified_path_safety_accepts_safe_vertical_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: True)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: True)

    assert rover.is_path_fully_safe(0, 0, 0, 5) is True

def test_unified_path_safety_rejects_unsafe_map(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: False)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: True)

    assert rover.is_path_fully_safe(0, 0, 5, 5) is False


def test_unified_path_safety_skips_footprint_check_after_map_failure(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    footprint_calls = []

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: False)
    monkeypatch.setattr(
        rover,
        "is_path_footprint_safe",
        lambda *args: footprint_calls.append(args) or True
    )

    assert rover.is_path_fully_safe(0, 0, 5, 5) is False
    assert footprint_calls == []

def test_unified_path_safety_rejects_unsafe_footprint(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: True)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: False)

    assert rover.is_path_fully_safe(0, 0, 5, 5) is False


def test_unified_path_safety_calls_both_checks_when_map_is_safe(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    calls = []

    monkeypatch.setattr(
        rover, "is_path_navigable",
        lambda *args: calls.append("map") or True
    )
    monkeypatch.setattr(
        rover, "is_path_footprint_safe",
        lambda *args: calls.append("footprint") or False
    )

    assert rover.is_path_fully_safe(0, 0, 5, 5) is False
    assert calls == ["map", "footprint"]

def test_unified_path_safety_forwards_correct_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    received = []

    monkeypatch.setattr(
        rover, "is_path_navigable",
        lambda *args: received.append(("map", args)) or True
    )
    monkeypatch.setattr(
        rover, "is_path_footprint_safe",
        lambda *args: received.append(("footprint", args)) or True
    )

    rover.is_path_fully_safe(1, 2, 7, 9)

    expected = (1, 2, 7, 9)

    assert received == [
        ("map", expected),
        ("footprint", expected)
    ]


def test_unified_path_safety_checks_map_before_footprint(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    execution_order = []

    monkeypatch.setattr(
        rover, "is_path_navigable",
        lambda *args: execution_order.append(1) or True
    )
    monkeypatch.setattr(
        rover, "is_path_footprint_safe",
        lambda *args: execution_order.append(2) or True
    )

    rover.is_path_fully_safe(0, 0, 3, 3)

    assert execution_order == [1, 2]


def test_unified_path_safety_preserves_negative_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    received = []

    monkeypatch.setattr(
        rover, "is_path_navigable",
        lambda *args: received.append(args) or True
    )
    monkeypatch.setattr(
        rover, "is_path_footprint_safe",
        lambda *args: True
    )

    assert rover.is_path_fully_safe(-5, -3, -1, -2) is True
    assert received == [(-5, -3, -1, -2)]

def test_unified_path_safety_accepts_zero_length_safe_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: True)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: True)

    assert rover.is_path_fully_safe(2, 2, 2, 2) is True


def test_unified_path_safety_rejects_zero_length_unsafe_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: False)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: True)

    assert rover.is_path_fully_safe(2, 2, 2, 2) is False


def test_position_navigable_accepts_free_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (5, 5))
    monkeypatch.setattr(rover, "classify_cell", lambda x, y: "FREE")

    assert rover.is_position_navigable(2.0, 2.0) is True


def test_position_navigable_rejects_occupied_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()


    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (5, 5))
    monkeypatch.setattr(rover, "classify_cell", lambda x, y: "OCCUPIED")

    assert rover.is_position_navigable(2.0, 2.0) is False


def test_position_navigable_rejects_unknown_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (5, 5))
    monkeypatch.setattr(rover, "classify_cell", lambda x, y: "UNKNOWN")

    assert rover.is_position_navigable(2.0, 2.0) is False


def test_position_navigable_rejects_negative_grid_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (-1, 5))

    assert rover.is_position_navigable(-1.0, 2.0) is False


def test_position_navigable_rejects_coordinates_outside_grid(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(
        rover, "world_to_grid",
        lambda x, y: (rover.grid_width, 5)
    )

    assert rover.is_position_navigable(100.0, 2.0) is False


def test_path_navigable_accepts_all_free_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(
        rover, "world_to_grid",
        lambda x, y: (2, 2) if x == 0 else (5, 2)
    )
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(2, 2), (3, 2), (4, 2), (5, 2)]
    )
    monkeypatch.setattr(rover, "classify_cell", lambda x, y: "FREE")

    assert rover.is_path_navigable(0, 0, 3, 0) is True


def test_path_navigable_rejects_occupied_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (2, 2))
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(2, 2), (3, 2), (4, 2)]
    )
    monkeypatch.setattr(
        rover, "classify_cell",
        lambda x, y: "OCCUPIED" if x == 3 else "FREE"
    )

    assert rover.is_path_navigable(0, 0, 2, 0) is False


def test_path_navigable_rejects_unknown_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (2, 2))
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(2, 2), (3, 2), (4, 2)]
    )
    monkeypatch.setattr(
        rover, "classify_cell",
        lambda x, y: "UNKNOWN" if x == 3 else "FREE"
    )

    assert rover.is_path_navigable(0, 0, 2, 0) is False


def test_path_navigable_rejects_negative_grid_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (2, 2))
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(2, 2), (-1, 2)]
    )

    assert rover.is_path_navigable(0, 0, 2, 0) is False


def test_path_navigable_rejects_cell_beyond_grid_width(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (2, 2))
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(2, 2), (rover.grid_width, 2)]
    )

    assert rover.is_path_navigable(0, 0, 2, 0) is False


def test_path_navigable_rejects_cell_beyond_grid_height(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (2, 2))
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(2, 2), (2, rover.grid_height)]
    )

    assert rover.is_path_navigable(0, 0, 2, 0) is False


def test_path_navigable_checks_all_free_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    checked_cells = []

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (1, 1))
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(1, 1), (2, 1), (3, 1)]
    )
    monkeypatch.setattr(
        rover, "classify_cell",
        lambda x, y: checked_cells.append((x, y)) or "FREE"
    )

    assert rover.is_path_navigable(0, 0, 2, 0) is True
    assert checked_cells == [(1, 1), (2, 1), (3, 1)]

def test_path_navigable_checks_single_cell_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (4, 4))
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(4, 4)]
    )
    monkeypatch.setattr(rover, "classify_cell", lambda x, y: "FREE")

    assert rover.is_path_navigable(2, 2, 2, 2) is True


def test_path_navigable_rejects_single_occupied_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    monkeypatch.setattr(rover, "world_to_grid", lambda x, y: (4, 4))
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: [(4, 4)]
    )
    monkeypatch.setattr(rover, "classify_cell", lambda x, y: "OCCUPIED")

    assert rover.is_path_navigable(2, 2, 2, 2) is False


def test_path_navigable_preserves_start_and_end_grid_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    rover.create_occupancy_grid()

    received = []

    monkeypatch.setattr(
        rover, "world_to_grid",
        lambda x, y: (int(x), int(y))
    )
    monkeypatch.setattr(
        rover, "supercover_line",
        lambda *args: received.append(args) or [(1, 2)]
    )
    monkeypatch.setattr(rover, "classify_cell", lambda x, y: "FREE")

    assert rover.is_path_navigable(1, 2, 7, 8) is True
    assert received == [(1, 2, 7, 8)]


# ==========================================
# LESSON 25.87: WORLD-TO-GRID TESTS
# ==========================================

def test_world_to_grid_converts_positive_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(2.0, 3.0) == (4, 6)


def test_world_to_grid_converts_zero_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(0.0, 0.0) == (0, 0)


def test_world_to_grid_converts_x_coordinate_independently(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    grid_x, grid_y = rover.world_to_grid(4.0, 1.0)

    assert grid_x == 8
    assert grid_y == 2


def test_world_to_grid_converts_y_coordinate_independently(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    grid_x, grid_y = rover.world_to_grid(1.0, 5.0)

    assert grid_x == 2
    assert grid_y == 10


def test_world_to_grid_converts_exact_cell_boundaries(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(1.0, 1.5) == (2, 3)


def test_world_to_grid_truncates_fractional_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(1.24, 2.74) == (2, 5)


def test_world_to_grid_handles_coordinates_inside_first_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(0.1, 0.2) == (0, 0)


def test_world_to_grid_handles_negative_x_coordinate(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(-1.0, 2.0) == (-2, 4)


def test_world_to_grid_handles_negative_y_coordinate(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(2.0, -1.0) == (4, -2)


def test_world_to_grid_handles_both_negative_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(-1.0, -2.0) == (-2, -4)


def test_world_to_grid_truncates_negative_fractional_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(-0.9, -1.4) == (-1, -2)


def test_world_to_grid_converts_large_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.world_to_grid(50.0, 25.0) == (100, 50)


def test_world_to_grid_returns_integer_indices(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    result = rover.world_to_grid(2.3, 4.7)

    assert isinstance(result[0], int)
    assert isinstance(result[1], int)


def test_world_to_grid_returns_two_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    result = rover.world_to_grid(3.0, 4.0)

    assert isinstance(result, tuple)
    assert len(result) == 2


def test_world_to_grid_uses_configured_cell_size(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.cell_size = 1.0

    assert rover.world_to_grid(2.0, 3.0) == (2, 3)

# ==========================================
# LESSON 25.88: BRESENHAM LINE TESTS
# ==========================================

def test_bresenham_line_horizontal(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.bresenham_line(1, 2, 5, 2) == [
        (1, 2), (2, 2), (3, 2), (4, 2), (5, 2)
    ]


def test_bresenham_line_vertical(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.bresenham_line(3, 1, 3, 5) == [
        (3, 1), (3, 2), (3, 3), (3, 4), (3, 5)
    ]


def test_bresenham_line_diagonal(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.bresenham_line(1, 1, 4, 4) == [
        (1, 1), (2, 2), (3, 3), (4, 4)
    ]


def test_bresenham_line_negative_x_direction(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.bresenham_line(5, 2, 1, 2) == [
        (5, 2), (4, 2), (3, 2), (2, 2), (1, 2)
    ]


def test_bresenham_line_negative_y_direction(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.bresenham_line(2, 5, 2, 1) == [
        (2, 5), (2, 4), (2, 3), (2, 2), (2, 1)
    ]


def test_bresenham_line_reverse_diagonal(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.bresenham_line(5, 5, 1, 1) == [
        (5, 5), (4, 4), (3, 3), (2, 2), (1, 1)
    ]


def test_bresenham_line_steep_slope(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.bresenham_line(1, 1, 3, 6)

    assert cells[0] == (1, 1)
    assert cells[-1] == (3, 6)
    assert len(cells) == 6


def test_bresenham_line_shallow_slope(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.bresenham_line(1, 1, 6, 3)

    assert cells[0] == (1, 1)
    assert cells[-1] == (6, 3)
    assert len(cells) == 6


def test_bresenham_line_zero_length(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.bresenham_line(4, 7, 4, 7) == [(4, 7)]


def test_bresenham_line_preserves_start_point(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.bresenham_line(2, 3, 8, 6)

    assert cells[0] == (2, 3)


def test_bresenham_line_preserves_end_point(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.bresenham_line(2, 3, 8, 6)

    assert cells[-1] == (8, 6)


def test_bresenham_line_contains_no_duplicate_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.bresenham_line(1, 2, 8, 5)

    assert len(cells) == len(set(cells))


def test_bresenham_line_has_adjacent_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.bresenham_line(1, 1, 7, 4)

    for first, second in zip(cells, cells[1:]):
        assert max(
            abs(second[0] - first[0]),
            abs(second[1] - first[1])
        ) == 1


def test_bresenham_line_supports_negative_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.bresenham_line(-3, -2, 1, 2)

    assert cells[0] == (-3, -2)
    assert cells[-1] == (1, 2)


def test_bresenham_line_returns_list_of_coordinate_tuples(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.bresenham_line(0, 0, 3, 2)

    assert isinstance(cells, list)
    assert all(isinstance(cell, tuple) and len(cell) == 2 for cell in cells)


# ==========================================
# LESSON 25.89: SUPERCOVER LINE TESTS
# ==========================================

def test_supercover_line_horizontal(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.supercover_line(0, 2, 4, 2) == [
        (0, 2), (1, 2), (2, 2), (3, 2), (4, 2)
    ]


def test_supercover_line_vertical(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.supercover_line(2, 0, 2, 4) == [
        (2, 0), (2, 1), (2, 2), (2, 3), (2, 4)
    ]


def test_supercover_line_diagonal_includes_corner_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(0, 0, 2, 2)

    assert cells == [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (2, 1),
        (1, 2),
        (2, 2)
    ]


def test_supercover_line_single_diagonal_step(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.supercover_line(0, 0, 1, 1) == [
        (0, 0), (1, 0), (0, 1), (1, 1)
    ]


def test_supercover_line_reverse_horizontal(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.supercover_line(4, 2, 0, 2) == [
        (4, 2), (3, 2), (2, 2), (1, 2), (0, 2)
    ]


def test_supercover_line_reverse_vertical(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.supercover_line(2, 4, 2, 0) == [
        (2, 4), (2, 3), (2, 2), (2, 1), (2, 0)
    ]


def test_supercover_line_reverse_diagonal(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(2, 2, 0, 0)

    assert cells[0] == (2, 2)
    assert cells[-1] == (0, 0)
    assert (1, 2) in cells
    assert (2, 1) in cells


def test_supercover_line_zero_length(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.supercover_line(3, 5, 3, 5) == [(3, 5)]


def test_supercover_line_steep_slope(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(0, 0, 2, 5)

    assert cells[0] == (0, 0)
    assert cells[-1] == (2, 5)
    assert (1, 2) in cells


def test_supercover_line_shallow_slope(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(0, 0, 5, 2)

    assert cells[0] == (0, 0)
    assert cells[-1] == (5, 2)
    assert (2, 1) in cells


def test_supercover_line_supports_negative_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(-2, -2, 0, 0)

    assert cells[0] == (-2, -2)
    assert cells[-1] == (0, 0)
    assert (-1, -2) in cells
    assert (-2, -1) in cells


def test_supercover_line_contains_no_duplicate_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(0, 0, 5, 3)

    assert len(cells) == len(set(cells))


def test_supercover_line_preserves_both_endpoints(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(2, 3, 8, 6)

    assert cells[0] == (2, 3)
    assert cells[-1] == (8, 6)


def test_supercover_line_returns_coordinate_tuples(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(0, 0, 3, 2)

    assert isinstance(cells, list)
    assert all(
        isinstance(cell, tuple) and len(cell) == 2
        for cell in cells
    )


def test_supercover_line_corner_crossing_has_all_four_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    cells = rover.supercover_line(5, 5, 6, 6)

    assert (5, 5) in cells
    assert (6, 5) in cells
    assert (5, 6) in cells
    assert (6, 6) in cells

# ==========================================
# LESSON 25.90: LOG ODDS TO PROBABILITY TESTS
# ==========================================

def test_log_odds_zero_returns_fifty_percent(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.log_odds_to_probability(0) == 0.5


def test_log_odds_positive_returns_probability_above_half(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.log_odds_to_probability(2) > 0.5


def test_log_odds_negative_returns_probability_below_half(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert rover.log_odds_to_probability(-2) < 0.5


def test_log_odds_one_returns_expected_probability(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert math.isclose(
        rover.log_odds_to_probability(1),
        0.7310585786,
        rel_tol=1e-8
    )


def test_log_odds_negative_one_returns_expected_probability(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert math.isclose(
        rover.log_odds_to_probability(-1),
        0.2689414214,
        rel_tol=1e-8
    )


def test_log_odds_positive_and_negative_are_symmetric(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    positive = rover.log_odds_to_probability(3)
    negative = rover.log_odds_to_probability(-3)

    assert math.isclose(positive + negative, 1.0)


def test_log_odds_large_positive_approaches_one(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    probability = rover.log_odds_to_probability(10)

    assert probability > 0.999


def test_log_odds_large_negative_approaches_zero(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    probability = rover.log_odds_to_probability(-10)

    assert probability < 0.001


def test_log_odds_probability_is_within_zero_and_one(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    for value in [-10, -5, -1, 0, 1, 5, 10]:
        probability = rover.log_odds_to_probability(value)

        assert 0.0 < probability < 1.0


def test_log_odds_probability_increases_with_log_odds(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    values = [-3, -2, -1, 0, 1, 2, 3]
    probabilities = [
        rover.log_odds_to_probability(value)
        for value in values
    ]

    assert probabilities == sorted(probabilities)


def test_log_odds_probability_returns_float(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    result = rover.log_odds_to_probability(2)

    assert isinstance(result, float)


def test_log_odds_probability_of_half_log_odds_is_correct(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert math.isclose(
        rover.log_odds_to_probability(0.5),
        0.6224593312,
        rel_tol=1e-8
    )


def test_log_odds_probability_of_two_is_correct(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert math.isclose(
        rover.log_odds_to_probability(2),
        0.880797078,
        rel_tol=1e-8
    )


def test_log_odds_probability_of_negative_two_is_correct(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    assert math.isclose(
        rover.log_odds_to_probability(-2),
        0.119202922,
        rel_tol=1e-8
    )


def test_log_odds_probability_is_reproducible(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])

    first = rover.log_odds_to_probability(1.75)
    second = rover.log_odds_to_probability(1.75)

    assert first == second


# ==========================================
# LESSON 25.91: UPDATE CELL LOG ODDS TESTS
# ==========================================

def test_update_cell_log_odds_increases_occupied_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    initial = rover.log_odds_grid[5, 5]

    rover.update_cell_log_odds(5, 5, True)

    assert rover.log_odds_grid[5, 5] > initial


def test_update_cell_log_odds_decreases_free_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    initial = rover.log_odds_grid[5, 5]

    rover.update_cell_log_odds(5, 5, False)

    assert rover.log_odds_grid[5, 5] < initial


def test_update_cell_log_odds_uses_occupied_evidence(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.update_cell_log_odds(5, 5, True)

    assert rover.log_odds_grid[5, 5] == rover.occupied_log_odds


def test_update_cell_log_odds_uses_free_evidence(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.update_cell_log_odds(5, 5, False)

    assert rover.log_odds_grid[5, 5] == rover.free_log_odds


def test_update_cell_log_odds_accumulates_occupied_observations(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.update_cell_log_odds(5, 5, True)
    first = rover.log_odds_grid[5, 5]

    rover.update_cell_log_odds(5, 5, True)
    second = rover.log_odds_grid[5, 5]

    assert second > first


def test_update_cell_log_odds_accumulates_free_observations(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.update_cell_log_odds(5, 5, False)
    first = rover.log_odds_grid[5, 5]

    rover.update_cell_log_odds(5, 5, False)
    second = rover.log_odds_grid[5, 5]

    assert second < first


def test_update_cell_log_odds_clips_upper_limit(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = 4.9

    rover.update_cell_log_odds(5, 5, True)

    assert rover.log_odds_grid[5, 5] == 5.0


def test_update_cell_log_odds_clips_lower_limit(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = -4.9

    rover.update_cell_log_odds(5, 5, False)

    assert rover.log_odds_grid[5, 5] == -5.0


def test_update_cell_log_odds_does_not_exceed_upper_limit(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = 5.0

    rover.update_cell_log_odds(5, 5, True)

    assert rover.log_odds_grid[5, 5] == 5.0


def test_update_cell_log_odds_does_not_exceed_lower_limit(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = -5.0

    rover.update_cell_log_odds(5, 5, False)

    assert rover.log_odds_grid[5, 5] == -5.0


def test_update_cell_log_odds_rejects_negative_x(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    before = rover.log_odds_grid.copy()

    rover.update_cell_log_odds(-1, 5, True)

    assert np.array_equal(rover.log_odds_grid, before)


def test_update_cell_log_odds_rejects_negative_y(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    before = rover.log_odds_grid.copy()

    rover.update_cell_log_odds(5, -1, True)

    assert np.array_equal(rover.log_odds_grid, before)


def test_update_cell_log_odds_rejects_x_outside_grid(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    before = rover.log_odds_grid.copy()

    rover.update_cell_log_odds(rover.grid_width, 5, True)

    assert np.array_equal(rover.log_odds_grid, before)


def test_update_cell_log_odds_rejects_y_outside_grid(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    before = rover.log_odds_grid.copy()

    rover.update_cell_log_odds(5, rover.grid_height, True)

    assert np.array_equal(rover.log_odds_grid, before)


def test_update_cell_log_odds_does_not_modify_other_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    before = rover.log_odds_grid.copy()

    rover.update_cell_log_odds(5, 5, True)

    assert rover.log_odds_grid[5, 5] != before[5, 5]
    before[5, 5] = rover.log_odds_grid[5, 5]

    assert np.array_equal(rover.log_odds_grid, before)



# ==========================================
# LESSON 25.92: CLASSIFY CELL TESTS
# ==========================================

def test_classify_cell_returns_free_for_low_probability(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = -2.0

    assert rover.classify_cell(5, 5) == "FREE"


def test_classify_cell_returns_uncertain_for_middle_probability(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = 0.0

    assert rover.classify_cell(5, 5) == "UNCERTAIN"


def test_classify_cell_returns_occupied_for_high_probability(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = 2.0

    assert rover.classify_cell(5, 5) == "OCCUPIED"


def test_classify_cell_accepts_exact_free_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = math.log(0.30 / 0.70)

    assert rover.classify_cell(5, 5) == "FREE"


def test_classify_cell_rejects_probability_just_above_free_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    probability = 0.3001
    rover.log_odds_grid[5, 5] = math.log(
        probability / (1.0 - probability)
    )

    assert rover.classify_cell(5, 5) == "UNCERTAIN"


def test_classify_cell_accepts_probability_just_below_free_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    probability = 0.2999
    rover.log_odds_grid[5, 5] = math.log(
        probability / (1.0 - probability)
    )

    assert rover.classify_cell(5, 5) == "FREE"


def test_classify_cell_returns_uncertain_just_below_occupied_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    probability = 0.6499
    rover.log_odds_grid[5, 5] = math.log(
        probability / (1.0 - probability)
    )

    assert rover.classify_cell(5, 5) == "UNCERTAIN"


def test_classify_cell_returns_occupied_at_exact_occupied_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    probability = 0.65
    rover.log_odds_grid[5, 5] = math.log(
        probability / (1.0 - probability)
    )

    assert rover.classify_cell(5, 5) == "OCCUPIED"


def test_classify_cell_returns_occupied_above_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    probability = 0.6501
    rover.log_odds_grid[5, 5] = math.log(
        probability / (1.0 - probability)
    )

    assert rover.classify_cell(5, 5) == "OCCUPIED"


def test_classify_cell_classifies_zero_log_odds_as_uncertain(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = 0.0

    assert rover.classify_cell(5, 5) == "UNCERTAIN"


def test_classify_cell_classifies_maximum_log_odds_as_occupied(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = 5.0

    assert rover.classify_cell(5, 5) == "OCCUPIED"


def test_classify_cell_classifies_minimum_log_odds_as_free(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[5, 5] = -5.0

    assert rover.classify_cell(5, 5) == "FREE"


def test_classify_cell_uses_correct_row_and_column(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[3, 7] = 5.0
    rover.log_odds_grid[7, 3] = -5.0

    assert rover.classify_cell(7, 3) == "OCCUPIED"


def test_classify_cell_does_not_modify_log_odds_grid(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    before = rover.log_odds_grid.copy()

    rover.classify_cell(5, 5)

    assert np.array_equal(rover.log_odds_grid, before)


def test_classify_cell_returns_valid_classification(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    result = rover.classify_cell(5, 5)

    assert result in ("FREE", "UNCERTAIN", "OCCUPIED")



# ==========================================
# LESSON 25.93: POSITION NAVIGABILITY TESTS
# ==========================================

def test_position_navigable_accepts_free_cell_in_real_grid(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[4, 4] = -5.0

    assert rover.is_position_navigable(2.0, 2.0) is True


def test_position_navigable_rejects_occupied_cell_in_real_grid(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[4, 4] = 5.0

    assert rover.is_position_navigable(2.0, 2.0) is False


def test_position_navigable_rejects_uncertain_cell_in_real_grid(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[4, 4] = 0.0

    assert rover.is_position_navigable(2.0, 2.0) is False


def test_position_navigable_accepts_origin_when_free(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[0, 0] = -5.0

    assert rover.is_position_navigable(0.0, 0.0) is True


def test_position_navigable_rejects_negative_x(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.is_position_navigable(-0.5, 2.0) is False


def test_position_navigable_rejects_negative_y(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.is_position_navigable(2.0, -0.5) is False


def test_position_navigable_rejects_x_at_upper_map_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.is_position_navigable(rover.map_size, 2.0) is False


def test_position_navigable_rejects_y_at_upper_map_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    assert rover.is_position_navigable(2.0, rover.map_size) is False


def test_position_navigable_accepts_last_valid_x_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[4, rover.grid_width - 1] = -5.0

    x = (rover.grid_width - 1) * rover.cell_size

    assert rover.is_position_navigable(x, 2.0) is True


def test_position_navigable_accepts_last_valid_y_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[rover.grid_height - 1, 4] = -5.0

    y = (rover.grid_height - 1) * rover.cell_size

    assert rover.is_position_navigable(2.0, y) is True


def test_position_navigable_uses_correct_grid_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[4, 4] = -5.0
    rover.log_odds_grid[4, 5] = 5.0

    assert rover.is_position_navigable(2.0, 2.0) is True
    assert rover.is_position_navigable(2.5, 2.0) is False


def test_position_navigable_does_not_modify_map(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    before = rover.log_odds_grid.copy()

    rover.is_position_navigable(2.0, 2.0)

    assert np.array_equal(rover.log_odds_grid, before)


def test_position_navigable_does_not_modify_rover_position(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(x=3.0, y=4.0, obstacles=[])
    rover.create_occupancy_grid()

    original_position = (rover.x, rover.y)

    rover.is_position_navigable(2.0, 2.0)

    assert (rover.x, rover.y) == original_position


def test_position_navigable_does_not_modify_trajectory(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)
    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    original_path = (
        rover.path_x.copy(),
        rover.path_y.copy(),
        rover.path_theta.copy()
    )

    rover.is_position_navigable(2.0, 2.0)

    assert rover.path_x == original_path[0]
    assert rover.path_y == original_path[1]
    assert rover.path_theta == original_path[2]


# ==========================================
# LESSON 25.94: PATH NAVIGABILITY TESTS
# ==========================================

def test_path_navigable_accepts_fully_free_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[:, :] = -5.0

    assert rover.is_path_navigable(1.0, 1.0, 4.0, 1.0) is True


def test_path_navigable_rejects_path_crossing_occupied_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[:, :] = -5.0
    rover.log_odds_grid[2, 4] = 5.0

    assert rover.is_path_navigable(1.0, 1.0, 4.0, 1.0) is False


def test_path_navigable_rejects_path_crossing_uncertain_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[:, :] = -5.0
    rover.log_odds_grid[2, 4] = 0.0

    assert rover.is_path_navigable(1.0, 1.0, 4.0, 1.0) is False


def test_path_navigable_rejects_path_with_out_of_bounds_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[:, :] = -5.0

    assert rover.is_path_navigable(1.0, 1.0, 20.0, 1.0) is False


def test_path_navigable_rejects_negative_start_coordinate(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[:, :] = -5.0

    assert rover.is_path_navigable(-0.5, 1.0, 4.0, 1.0) is False


def test_path_navigable_checks_diagonal_corner_cells(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[:, :] = -5.0

    # The supercover algorithm must include cells touched
    # at the diagonal grid corner.
    rover.log_odds_grid[1, 2] = 5.0

    assert rover.is_path_navigable(0.5, 0.5, 2.0, 2.0) is False


def test_path_navigable_accepts_free_zero_length_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[2, 2] = -5.0

    assert rover.is_path_navigable(1.0, 1.0, 1.0, 1.0) is True


def test_path_navigable_rejects_zero_length_path_in_occupied_cell(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])
    rover.create_occupancy_grid()

    rover.log_odds_grid[2, 2] = 5.0

    assert rover.is_path_navigable(1.0, 1.0, 1.0, 1.0) is False


# ==========================================
# LESSON 25.95: OBSTACLE INFLATION TESTS
# ==========================================

def test_inflated_obstacle_adds_rover_radius(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(
        obstacles=[(5.0, 3.0, 0.5)]
    )

    result = rover.get_inflated_obstacles()

    assert result == [(5.0, 3.0, 0.9)]


def test_inflated_obstacles_handles_multiple_obstacles(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(
        obstacles=[
            (5.0, 3.0, 0.5),
            (8.0, 6.0, 1.0),
            (2.0, 9.0, 0.2)
        ]
    )

    result = rover.get_inflated_obstacles()

    assert result == [
        (5.0, 3.0, 0.9),
        (8.0, 6.0, 1.4),
        (2.0, 9.0, 0.6000000000000001)
    ]


def test_inflated_obstacles_uses_custom_rover_radius(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(
        obstacles=[(4.0, 4.0, 0.5)]
    )

    rover.radius = 0.8

    result = rover.get_inflated_obstacles()

    assert math.isclose(result[0][2], 1.3)


def test_inflated_obstacles_handles_empty_obstacle_list(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    assert rover.get_inflated_obstacles() == []


def test_inflated_obstacles_does_not_modify_original_data(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    obstacles = [
        (5.0, 3.0, 0.5),
        (8.0, 6.0, 1.0)
    ]

    rover = Rover(obstacles=obstacles)

    original_obstacles = rover.obstacles.copy()

    rover.get_inflated_obstacles()

    assert rover.obstacles == original_obstacles


# ==========================================
# LESSON 25.96: POSITION FOOTPRINT SAFETY
# ==========================================

def test_footprint_safety_accepts_position_beyond_safety_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(5.0, 5.0, 0.5)])

    # Required distance is 0.5 + 0.4 + 0.5 = 1.4
    assert rover.is_position_footprint_safe(6.41, 5.0) is True


def test_footprint_safety_rejects_exact_safety_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(5.0, 5.0, 0.5)])

    assert rover.is_position_footprint_safe(6.4, 5.0) is False


def test_footprint_safety_rejects_position_inside_safety_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(5.0, 5.0, 0.5)])

    assert rover.is_position_footprint_safe(6.0, 5.0) is False


def test_footprint_safety_uses_custom_rover_radius(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(5.0, 5.0, 0.5)])
    rover.radius = 0.8

    # Required distance = 0.5 + 0.8 + 0.5 = 1.8
    assert rover.is_position_footprint_safe(6.81, 5.0) is True


def test_footprint_safety_rejects_position_near_any_obstacle(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(
        obstacles=[
            (2.0, 2.0, 0.5),
            (8.0, 8.0, 0.5)
        ]
    )

    # Safe relative to the first obstacle, unsafe relative to the second.
    assert rover.is_position_footprint_safe(6.8, 8.0) is False


def test_footprint_safety_accepts_position_with_no_obstacles(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    assert rover.is_position_footprint_safe(0.0, 0.0) is True


def test_footprint_safety_does_not_modify_rover_state(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(
        x=2.0,
        y=3.0,
        theta=45.0,
        obstacles=[(8.0, 8.0, 0.5)]
    )

    original_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x.copy(),
        rover.path_y.copy(),
        rover.path_theta.copy()
    )

    rover.is_position_footprint_safe(3.0, 3.0)

    assert (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x,
        rover.path_y,
        rover.path_theta
    ) == original_state


# ==========================================
# LESSON 25.97: PATH FOOTPRINT SAFETY TESTS
# ==========================================

def test_path_footprint_accepts_clear_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(5.0, 5.0, 0.5)])

    assert rover.is_path_footprint_safe(1.0, 1.0, 3.0, 1.0) is True


def test_path_footprint_rejects_path_crossing_obstacle(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(5.0, 5.0, 0.5)])

    assert rover.is_path_footprint_safe(2.0, 5.0, 8.0, 5.0) is False


def test_path_footprint_checks_start_position(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(2.0, 2.0, 0.5)])

    assert rover.is_path_footprint_safe(2.0, 2.0, 8.0, 8.0) is False


def test_path_footprint_checks_destination_position(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(8.0, 8.0, 0.5)])

    assert rover.is_path_footprint_safe(2.0, 2.0, 8.0, 8.0) is False


def test_path_footprint_checks_zero_length_path(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[(5.0, 5.0, 0.5)])

    assert rover.is_path_footprint_safe(2.0, 2.0, 2.0, 2.0) is True


def test_path_footprint_stops_after_first_unsafe_sample(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    checked_positions = []

    def fake_position_safety(x, y):
        checked_positions.append((x, y))
        return False

    monkeypatch.setattr(
        rover,
        "is_position_footprint_safe",
        fake_position_safety
    )

    result = rover.is_path_footprint_safe(1.0, 1.0, 3.0, 1.0)

    assert result is False
    assert checked_positions == [(1.0, 1.0)]


def test_path_footprint_uses_maximum_sample_spacing(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    checked_positions = []

    def fake_position_safety(x, y):
        checked_positions.append((x, y))
        return True

    monkeypatch.setattr(
        rover,
        "is_position_footprint_safe",
        fake_position_safety
    )

    result = rover.is_path_footprint_safe(0.0, 0.0, 1.0, 0.0)

    assert result is True
    assert checked_positions[0] == (0.0, 0.0)
    assert checked_positions[-1] == (1.0, 0.0)
    assert len(checked_positions) == 11

    for first, second in zip(checked_positions, checked_positions[1:]):
        spacing = math.hypot(
            second[0] - first[0],
            second[1] - first[1]
        )

        assert spacing <= 0.1 + 1e-9


# ==========================================
# LESSON 25.98: UNIFIED PATH SAFETY TESTS
# ==========================================

def test_path_fully_safe_accepts_when_both_checks_pass(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: True)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: True)

    assert rover.is_path_fully_safe(1.0, 2.0, 4.0, 5.0) is True


def test_path_fully_safe_rejects_when_map_check_fails(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    footprint_called = []

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: False)
    monkeypatch.setattr(
        rover,
        "is_path_footprint_safe",
        lambda *args: footprint_called.append(True)
    )

    assert rover.is_path_fully_safe(1.0, 2.0, 4.0, 5.0) is False
    assert footprint_called == []


def test_path_fully_safe_rejects_when_footprint_check_fails(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: True)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: False)

    assert rover.is_path_fully_safe(1.0, 2.0, 4.0, 5.0) is False


def test_path_fully_safe_passes_correct_coordinates_to_both_checks(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    received_arguments = []

    def fake_map_check(*args):
        received_arguments.append(("map", args))
        return True

    def fake_footprint_check(*args):
        received_arguments.append(("footprint", args))
        return True

    monkeypatch.setattr(rover, "is_path_navigable", fake_map_check)
    monkeypatch.setattr(rover, "is_path_footprint_safe", fake_footprint_check)

    coordinates = (1.5, 2.5, 7.5, 8.5)

    rover.is_path_fully_safe(*coordinates)

    assert received_arguments == [
        ("map", coordinates),
        ("footprint", coordinates)
    ]


def test_path_fully_safe_checks_map_before_footprint(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    execution_order = []

    def fake_map_check(*args):
        execution_order.append("map")
        return True

    def fake_footprint_check(*args):
        execution_order.append("footprint")
        return True

    monkeypatch.setattr(rover, "is_path_navigable", fake_map_check)
    monkeypatch.setattr(rover, "is_path_footprint_safe", fake_footprint_check)

    rover.is_path_fully_safe(1.0, 1.0, 3.0, 3.0)

    assert execution_order == ["map", "footprint"]


def test_path_fully_safe_does_not_modify_rover_position(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, theta=45.0, obstacles=[])

    monkeypatch.setattr(rover, "is_path_navigable", lambda *args: True)
    monkeypatch.setattr(rover, "is_path_footprint_safe", lambda *args: True)

    original_state = (rover.x, rover.y, rover.theta)

    rover.is_path_fully_safe(1.0, 2.0, 4.0, 5.0)

    assert (rover.x, rover.y, rover.theta) == original_state



# ==========================================
# LESSON 25.99: CANDIDATE PATH EVALUATION
# ==========================================

def test_candidate_path_calculates_zero_degree_destination(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    result = rover.evaluate_candidate_path(0, 4.0)

    assert math.isclose(result["end_x"], 6.0)
    assert math.isclose(result["end_y"], 3.0)
    assert result["safe"] is True


def test_candidate_path_calculates_ninety_degree_destination(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    result = rover.evaluate_candidate_path(90, 4.0)

    assert math.isclose(result["end_x"], 2.0, abs_tol=1e-9)
    assert math.isclose(result["end_y"], 7.0)


def test_candidate_path_calculates_diagonal_destination(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    result = rover.evaluate_candidate_path(45, math.sqrt(2))

    assert math.isclose(result["end_x"], 3.0)
    assert math.isclose(result["end_y"], 4.0)


def test_candidate_path_handles_negative_angle(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    result = rover.evaluate_candidate_path(-90, 2.0)

    assert math.isclose(result["end_x"], 2.0, abs_tol=1e-9)
    assert math.isclose(result["end_y"], 1.0)


def test_candidate_path_handles_angle_above_360_degrees(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    result = rover.evaluate_candidate_path(450, 2.0)

    assert math.isclose(result["end_x"], 2.0, abs_tol=1e-9)
    assert math.isclose(result["end_y"], 5.0)


def test_candidate_path_preserves_original_angle_in_result(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    result = rover.evaluate_candidate_path(-30, 2.0)

    assert result["angle"] == -30


def test_candidate_path_passes_correct_coordinates_to_safety_check(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, obstacles=[])

    received_arguments = []

    def fake_safety_check(*args):
        received_arguments.append(args)
        return True

    monkeypatch.setattr(rover, "is_path_fully_safe", fake_safety_check)

    rover.evaluate_candidate_path(0, 4.0)

    assert len(received_arguments) == 1
    assert received_arguments[0] == (2.0, 3.0, 6.0, 3.0)


def test_candidate_path_propagates_unsafe_result(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: False)

    result = rover.evaluate_candidate_path(30, 3.0)

    assert result["safe"] is False



# ==========================================
# LESSON 25.100: CANDIDATE PATH GENERATION
# ==========================================

def test_generate_candidate_paths_returns_seven_candidates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(
        rover,
        "evaluate_candidate_path",
        lambda angle, distance: {
            "angle": angle,
            "end_x": 0.0,
            "end_y": 0.0,
            "safe": True
        }
    )

    candidates = rover.generate_candidate_paths(3.0)

    assert len(candidates) == 7


def test_generate_candidate_paths_uses_all_expected_angles(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    evaluated_angles = []

    def fake_evaluate(angle, distance):
        evaluated_angles.append(angle)
        return {"angle": angle, "safe": True}

    monkeypatch.setattr(rover, "evaluate_candidate_path", fake_evaluate)

    rover.generate_candidate_paths(3.0)

    assert evaluated_angles == [0, 30, -30, 60, -60, 90, -90]


def test_generate_candidate_paths_passes_same_distance_to_every_candidate(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    received_distances = []

    def fake_evaluate(angle, distance):
        received_distances.append(distance)
        return {"angle": angle, "safe": True}

    monkeypatch.setattr(rover, "evaluate_candidate_path", fake_evaluate)

    rover.generate_candidate_paths(4.5)

    assert received_distances == [4.5] * 7


def test_generate_candidate_paths_preserves_evaluation_results(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    def fake_evaluate(angle, distance):
        return {
            "angle": angle,
            "end_x": float(angle),
            "end_y": distance,
            "safe": angle == 30
        }

    monkeypatch.setattr(rover, "evaluate_candidate_path", fake_evaluate)

    candidates = rover.generate_candidate_paths(2.0)

    assert candidates[1] == {
        "angle": 30,
        "end_x": 30.0,
        "end_y": 2.0,
        "safe": True
    }

    assert all(
        candidate["safe"] is False
        for candidate in candidates
        if candidate["angle"] != 30
    )


def test_generate_candidate_paths_does_not_modify_rover_state(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, theta=45.0, obstacles=[])

    monkeypatch.setattr(
        rover,
        "evaluate_candidate_path",
        lambda angle, distance: {"angle": angle, "safe": True}
    )

    original_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x.copy(),
        rover.path_y.copy(),
        rover.path_theta.copy()
    )

    rover.generate_candidate_paths(3.0)

    assert (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x,
        rover.path_y,
        rover.path_theta
    ) == original_state


# ==========================================
# LESSON 25.101: RECOVERY CANDIDATE TESTS
# ==========================================

def test_generate_recovery_candidates_returns_nine_candidates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    candidates = rover.generate_recovery_candidates(2.0)

    assert len(candidates) == 9


def test_generate_recovery_candidates_uses_expected_angles(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    candidates = rover.generate_recovery_candidates(2.0)

    assert [candidate["angle"] for candidate in candidates] == [
        15, -15, 45, -45, 90, -90, 135, -135, 180
    ]


def test_generate_recovery_candidates_calculates_correct_endpoint(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    candidates = rover.generate_recovery_candidates(2.0)

    candidate = next(
        item for item in candidates
        if item["angle"] == 90
    )

    assert math.isclose(candidate["end_x"], 2.0, abs_tol=1e-9)
    assert math.isclose(candidate["end_y"], 5.0)


def test_generate_recovery_candidates_checks_every_candidate(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    checked_paths = []

    def fake_safety_check(*args):
        checked_paths.append(args)
        return True

    monkeypatch.setattr(rover, "is_path_fully_safe", fake_safety_check)

    rover.generate_recovery_candidates(2.0)

    assert len(checked_paths) == 9

    assert checked_paths[0][:2] == (7.0, 4.0)


def test_generate_recovery_candidates_preserves_safety_results(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(
        rover,
        "is_path_fully_safe",
        lambda start_x, start_y, end_x, end_y: end_y > 4.0
    )

    candidates = rover.generate_recovery_candidates(2.0)

    assert all(
        candidate["safe"] is True
        for candidate in candidates
        if candidate["angle"] == 15
    )

    assert candidates[-1]["safe"] is False


def test_generate_recovery_candidates_does_not_modify_rover_state(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, theta=45.0, obstacles=[])

    monkeypatch.setattr(rover, "is_path_fully_safe", lambda *args: True)

    original_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x.copy(),
        rover.path_y.copy(),
        rover.path_theta.copy()
    )

    rover.generate_recovery_candidates(2.0)

    assert (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x,
        rover.path_y,
        rover.path_theta
    ) == original_state


# ==========================================
# LESSON 25.102: BEST CANDIDATE SELECTION TESTS
# ==========================================

def test_select_best_candidate_chooses_smallest_absolute_angle(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 45, "end_x": 8, "end_y": 5, "safe": True},
        {"angle": -15, "end_x": 9, "end_y": 4, "safe": True},
        {"angle": 30, "end_x": 8, "end_y": 6, "safe": True}
    ]

    selected = rover.select_best_candidate(candidates)

    assert selected is candidates[1]


def test_select_best_candidate_ignores_unsafe_candidates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 0, "end_x": 9, "end_y": 4, "safe": False},
        {"angle": 15, "end_x": 9, "end_y": 5, "safe": True},
        {"angle": -30, "end_x": 8, "end_y": 3, "safe": True}
    ]

    selected = rover.select_best_candidate(candidates)

    assert selected is candidates[1]


def test_select_best_candidate_returns_none_when_no_candidate_is_safe(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 0, "end_x": 9, "end_y": 4, "safe": False},
        {"angle": 15, "end_x": 9, "end_y": 5, "safe": False}
    ]

    assert rover.select_best_candidate(candidates) is None


def test_select_best_candidate_returns_none_for_empty_list(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    assert rover.select_best_candidate([]) is None


def test_select_best_candidate_preserves_first_candidate_on_angle_tie(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 20, "end_x": 8, "end_y": 5, "safe": True},
        {"angle": -20, "end_x": 9, "end_y": 3, "safe": True}
    ]

    selected = rover.select_best_candidate(candidates)

    assert selected is candidates[0]


# ==========================================
# LESSON 25.103: TURN ANGLE CALCULATION TESTS
# ==========================================

def test_calculate_turn_angle_clockwise(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(theta=30.0, obstacles=[])

    assert rover.calculate_turn_angle(90.0) == 60.0


def test_calculate_turn_angle_counterclockwise(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(theta=90.0, obstacles=[])

    assert rover.calculate_turn_angle(30.0) == -60.0


def test_calculate_turn_angle_crosses_zero_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(theta=350.0, obstacles=[])

    assert rover.calculate_turn_angle(10.0) == 20.0


def test_calculate_turn_angle_crosses_360_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(theta=10.0, obstacles=[])

    assert rover.calculate_turn_angle(350.0) == -20.0


def test_calculate_turn_angle_180_degree_boundary(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(theta=0.0, obstacles=[])

    assert rover.calculate_turn_angle(180.0) == -180.0


def test_calculate_turn_angle_does_not_modify_heading(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(theta=135.0, obstacles=[])

    original_heading = rover.theta

    rover.calculate_turn_angle(270.0)

    assert rover.theta == original_heading


# ==========================================
# LESSON 25.104: GOAL DISTANCE TESTS
# ==========================================

def test_calculate_goal_distance_horizontal(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    distance = rover.calculate_goal_distance(2, 3, 7, 3)

    assert distance == 5.0


def test_calculate_goal_distance_vertical(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    distance = rover.calculate_goal_distance(2, 3, 2, 9)

    assert distance == 6.0


def test_calculate_goal_distance_diagonal(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    distance = rover.calculate_goal_distance(0, 0, 3, 4)

    assert distance == 5.0


def test_calculate_goal_distance_same_position(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    distance = rover.calculate_goal_distance(5, 5, 5, 5)

    assert distance == 0.0


def test_calculate_goal_distance_negative_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    distance = rover.calculate_goal_distance(-3, -4, 0, 0)

    assert distance == 5.0


def test_calculate_goal_distance_returns_float(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    distance = rover.calculate_goal_distance(1, 1, 2, 2)

    assert isinstance(distance, float)
    assert math.isclose(distance, math.sqrt(2))


# ==========================================
# LESSON 25.105: GOAL REACHED TESTS
# ==========================================

def test_has_reached_goal_when_inside_tolerance(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=2.0, obstacles=[])

    assert rover.has_reached_goal(2.1, 2.1, tolerance=0.3) is True


def test_has_reached_goal_at_exact_tolerance(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=0.0, y=0.0, obstacles=[])

    assert rover.has_reached_goal(0.3, 0.0, tolerance=0.3) is True


def test_has_not_reached_goal_outside_tolerance(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=0.0, y=0.0, obstacles=[])

    assert rover.has_reached_goal(0.31, 0.0, tolerance=0.3) is False


def test_has_reached_goal_uses_custom_tolerance(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=0.0, y=0.0, obstacles=[])

    assert rover.has_reached_goal(0.8, 0.0, tolerance=1.0) is True
    assert rover.has_reached_goal(0.8, 0.0, tolerance=0.5) is False


def test_has_reached_goal_at_same_position(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=5.0, y=7.0, obstacles=[])

    assert rover.has_reached_goal(5.0, 7.0) is True


def test_has_reached_goal_does_not_modify_rover_state(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=3.0, y=4.0, theta=90.0, obstacles=[])

    original_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x.copy(),
        rover.path_y.copy(),
        rover.path_theta.copy()
    )

    rover.has_reached_goal(4.0, 4.0)

    assert (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x,
        rover.path_y,
        rover.path_theta
    ) == original_state


# ==========================================
# LESSON 25.106: NAVIGATION PROGRESS TESTS
# ==========================================

def test_has_made_progress_above_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=4.0, y=0.0, obstacles=[])

    assert rover.has_made_progress(
        previous_distance=5.0,
        goal_x=0.0,
        goal_y=0.0
    ) is True


def test_has_made_progress_at_exact_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=4.95, y=0.0, obstacles=[])

    assert rover.has_made_progress(
        previous_distance=5.0,
        goal_x=0.0,
        goal_y=0.0
    ) is True


def test_has_not_made_progress_below_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=4.98, y=0.0, obstacles=[])

    assert rover.has_made_progress(
        previous_distance=5.0,
        goal_x=0.0,
        goal_y=0.0
    ) is False


def test_has_made_progress_returns_false_without_movement(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=3.0, y=4.0, obstacles=[])

    assert rover.has_made_progress(
        previous_distance=5.0,
        goal_x=0.0,
        goal_y=0.0
    ) is False


def test_has_made_progress_returns_false_when_moving_away(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=6.0, y=0.0, obstacles=[])

    assert rover.has_made_progress(
        previous_distance=5.0,
        goal_x=0.0,
        goal_y=0.0
    ) is False


def test_has_made_progress_uses_custom_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=4.0, y=0.0, obstacles=[])

    assert rover.has_made_progress(
        previous_distance=5.0,
        goal_x=0.0,
        goal_y=0.0,
        minimum_progress=1.0
    ) is True

    assert rover.has_made_progress(
        previous_distance=5.0,
        goal_x=0.0,
        goal_y=0.0,
        minimum_progress=1.1
    ) is False


# ==========================================
# LESSON 25.107: GOAL PROGRESS EVALUATION TESTS
# ==========================================

def test_evaluate_goal_progress_calculates_distances(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=0.0, y=0.0, obstacles=[])

    candidate = {
        "angle": 0,
        "end_x": 3.0,
        "end_y": 4.0,
        "safe": True
    }

    result = rover.evaluate_goal_progress(candidate, 6.0, 8.0)

    assert result["current_distance"] == 10.0
    assert result["candidate_distance"] == 5.0


def test_evaluate_goal_progress_calculates_positive_progress(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=0.0, y=0.0, obstacles=[])

    candidate = {
        "angle": 0,
        "end_x": 2.0,
        "end_y": 0.0,
        "safe": True
    }

    result = rover.evaluate_goal_progress(candidate, 5.0, 0.0)

    assert result["progress"] == 2.0


def test_evaluate_goal_progress_detects_negative_progress(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=0.0, y=0.0, obstacles=[])

    candidate = {
        "angle": 180,
        "end_x": -2.0,
        "end_y": 0.0,
        "safe": True
    }

    result = rover.evaluate_goal_progress(candidate, 5.0, 0.0)

    assert result["progress"] == -2.0


def test_evaluate_goal_progress_preserves_candidate_safety(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidate = {
        "angle": 45,
        "end_x": 2.0,
        "end_y": 2.0,
        "safe": False
    }

    result = rover.evaluate_goal_progress(candidate, 5.0, 5.0)

    assert result["safe"] is False


def test_evaluate_goal_progress_returns_expected_fields(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidate = {
        "angle": 30,
        "end_x": 8.0,
        "end_y": 5.0,
        "safe": True
    }

    result = rover.evaluate_goal_progress(candidate, 10.0, 10.0)

    assert set(result.keys()) == {
        "angle",
        "current_distance",
        "candidate_distance",
        "progress",
        "safe",
        "end_x",
        "end_y"
    }


def test_evaluate_goal_progress_does_not_modify_rover_state(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, theta=45.0, obstacles=[])

    original_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x.copy(),
        rover.path_y.copy(),
        rover.path_theta.copy()
    )

    candidate = {
        "angle": 90,
        "end_x": 2.0,
        "end_y": 5.0,
        "safe": True
    }

    rover.evaluate_goal_progress(candidate, 10.0, 10.0)

    assert (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x,
        rover.path_y,
        rover.path_theta
    ) == original_state


# ==========================================
# LESSON 25.108: GOAL CANDIDATE EVALUATION TESTS
# ==========================================

def test_evaluate_goal_candidates_returns_all_results(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 0, "end_x": 2.0, "end_y": 0.0, "safe": True},
        {"angle": 30, "end_x": 2.0, "end_y": 2.0, "safe": False},
        {"angle": -30, "end_x": 3.0, "end_y": 0.0, "safe": True}
    ]

    results = rover.evaluate_goal_candidates(candidates, 5.0, 0.0)

    assert len(results) == len(candidates)


def test_evaluate_goal_candidates_preserves_candidate_order(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 45, "end_x": 2.0, "end_y": 2.0, "safe": True},
        {"angle": -15, "end_x": 3.0, "end_y": 1.0, "safe": True},
        {"angle": 90, "end_x": 1.0, "end_y": 3.0, "safe": False}
    ]

    results = rover.evaluate_goal_candidates(candidates, 5.0, 5.0)

    assert [result["angle"] for result in results] == [45, -15, 90]


def test_evaluate_goal_candidates_preserves_safety_status(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 0, "end_x": 2.0, "end_y": 0.0, "safe": True},
        {"angle": 90, "end_x": 0.0, "end_y": 2.0, "safe": False}
    ]

    results = rover.evaluate_goal_candidates(candidates, 5.0, 5.0)

    assert [result["safe"] for result in results] == [True, False]


def test_evaluate_goal_candidates_handles_empty_input(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    results = rover.evaluate_goal_candidates([], 5.0, 5.0)

    assert results == []


def test_evaluate_goal_candidates_does_not_modify_rover_state(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, theta=45.0, obstacles=[])

    original_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x.copy(),
        rover.path_y.copy(),
        rover.path_theta.copy()
    )

    candidates = [
        {"angle": 0, "end_x": 3.0, "end_y": 3.0, "safe": True},
        {"angle": 90, "end_x": 2.0, "end_y": 4.0, "safe": True}
    ]

    rover.evaluate_goal_candidates(candidates, 10.0, 10.0)

    assert (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x,
        rover.path_y,
        rover.path_theta
    ) == original_state


# ==========================================
# LESSON 25.109: GOAL CANDIDATE SELECTION TESTS
# ==========================================

def test_select_goal_candidate_chooses_greatest_progress(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 15, "progress": 0.5, "safe": True},
        {"angle": -30, "progress": 1.5, "safe": True},
        {"angle": 45, "progress": 0.8, "safe": True}
    ]

    selected = rover.select_goal_candidate(candidates)

    assert selected is candidates[1]


def test_select_goal_candidate_rejects_unsafe_candidate(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 0, "progress": 2.0, "safe": False},
        {"angle": 15, "progress": 0.5, "safe": True}
    ]

    selected = rover.select_goal_candidate(candidates)

    assert selected is candidates[1]


def test_select_goal_candidate_rejects_insufficient_progress(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 15, "progress": 0.04, "safe": True},
        {"angle": -15, "progress": 0.03, "safe": True}
    ]

    assert rover.select_goal_candidate(candidates) is None


def test_select_goal_candidate_accepts_exact_progress_threshold(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidate = {"angle": 15, "progress": 0.05, "safe": True}

    selected = rover.select_goal_candidate([candidate])

    assert selected is candidate


def test_select_goal_candidate_returns_none_for_empty_list(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    assert rover.select_goal_candidate([]) is None


def test_select_goal_candidate_preserves_first_candidate_on_tie(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 15, "progress": 1.0, "safe": True},
        {"angle": -15, "progress": 1.0, "safe": True}
    ]

    selected = rover.select_goal_candidate(candidates)

    assert selected is candidates[0]


def test_select_goal_candidate_does_not_modify_candidates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 15, "progress": 0.5, "safe": True},
        {"angle": -30, "progress": 1.5, "safe": True}
    ]

    original_candidates = [candidate.copy() for candidate in candidates]

    rover.select_goal_candidate(candidates)

    assert candidates == original_candidates


# ==========================================
# LESSON 25.110: GOAL-DIRECTED PATH PLANNER TESTS
# ==========================================

def test_plan_goal_directed_path_returns_selected_candidate(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    candidates = [
        {"angle": 15, "end_x": 8.0, "end_y": 5.0, "safe": True},
        {"angle": -15, "end_x": 9.0, "end_y": 5.0, "safe": True}
    ]

    evaluated = [
        {"angle": 15, "end_x": 8.0, "end_y": 5.0,
         "progress": 0.5, "safe": True},
        {"angle": -15, "end_x": 9.0, "end_y": 5.0,
         "progress": 1.5, "safe": True}
    ]

    monkeypatch.setattr(
        rover, "generate_candidate_paths",
        lambda distance: candidates
    )
    monkeypatch.setattr(
        rover, "evaluate_goal_candidates",
        lambda paths, gx, gy: evaluated
    )
    monkeypatch.setattr(
        rover, "select_goal_candidate",
        lambda results: results[1]
    )

    result = rover.plan_goal_directed_path(3.0, 10.0, 5.0)

    assert result is evaluated[1]


def test_plan_goal_directed_path_returns_none_when_selection_fails(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    monkeypatch.setattr(rover, "generate_candidate_paths", lambda distance: [])
    monkeypatch.setattr(rover, "evaluate_goal_candidates", lambda *args: [])
    monkeypatch.setattr(rover, "select_goal_candidate", lambda results: None)

    assert rover.plan_goal_directed_path(3.0, 10.0, 5.0) is None


def test_plan_goal_directed_path_passes_correct_distance(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    received_distances = []

    monkeypatch.setattr(
        rover,
        "generate_candidate_paths",
        lambda distance: received_distances.append(distance) or []
    )
    monkeypatch.setattr(rover, "evaluate_goal_candidates", lambda *args: [])
    monkeypatch.setattr(rover, "select_goal_candidate", lambda results: None)

    rover.plan_goal_directed_path(2.5, 10.0, 5.0)

    assert received_distances == [2.5]


def test_plan_goal_directed_path_passes_goal_coordinates(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(obstacles=[])

    received_arguments = []

    monkeypatch.setattr(rover, "generate_candidate_paths", lambda distance: [])
    monkeypatch.setattr(
        rover,
        "evaluate_goal_candidates",
        lambda candidates, gx, gy: received_arguments.append((gx, gy)) or []
    )
    monkeypatch.setattr(rover, "select_goal_candidate", lambda results: None)

    rover.plan_goal_directed_path(3.0, 12.0, 8.0)

    assert received_arguments == [(12.0, 8.0)]


def test_plan_goal_directed_path_does_not_modify_rover_state(monkeypatch):
    monkeypatch.setattr(Rover, "load_mission_history", lambda self: None)

    rover = Rover(x=2.0, y=3.0, theta=45.0, obstacles=[])

    monkeypatch.setattr(rover, "generate_candidate_paths", lambda distance: [])
    monkeypatch.setattr(rover, "evaluate_goal_candidates", lambda *args: [])
    monkeypatch.setattr(rover, "select_goal_candidate", lambda results: None)

    original_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x.copy(),
        rover.path_y.copy(),
        rover.path_theta.copy()
    )

    rover.plan_goal_directed_path(3.0, 10.0, 5.0)

    assert (
        rover.x,
        rover.y,
        rover.theta,
        rover.path_x,
        rover.path_y,
        rover.path_theta
    ) == original_state

def test_navigate_to_goal_succeeds_when_already_at_goal(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    result = rover.navigate_to_goal(
        goal_x=5.1,
        goal_y=5.0
    )

    assert result is True

    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0
    assert rover.successful_movements == 0
    assert rover.failed_movements == 0

    assert recorded_missions == ["SUCCESS"]



def test_navigate_to_goal_aborts_when_emergency_stop_is_active(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)
    rover.emergency_stop = True

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    planning_calls = []

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: planning_calls.append(args)
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0
    )

    assert result is False

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1
    assert rover.completed_missions == 0

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0

    assert planning_calls == []
    assert recorded_missions == ["FAILED"]


def test_navigate_to_goal_fails_when_recovery_fails(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: None
    )

    recovery_calls = []

    def mock_recovery(**kwargs):
        recovery_calls.append(kwargs)
        return False

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        mock_recovery
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0
    )

    assert result is False

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1
    assert rover.completed_missions == 0

    assert rover.navigation_steps == 1
    assert rover.failed_movements == 1

    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0
    assert rover.successful_movements == 0

    assert recovery_calls == [
        {"distance": 1.0, "goal_x": 10.0, "goal_y": 10.0}
    ]

    assert recorded_missions == ["FAILED"]


def test_navigate_to_goal_completes_after_successful_movement(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: {"angle": 0, "safe": True}
    )

    def mock_execution(candidate):
        rover.x = 9.9
        rover.y = 10.0
        return True

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        mock_execution
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0,
        step_distance=3.0,
        tolerance=0.3
    )

    assert result is True

    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0

    assert rover.navigation_steps == 1
    assert rover.normal_movements == 1
    assert rover.successful_movements == 1
    assert rover.failed_movements == 0

    assert rover.recovery_movements == 0

    assert rover.x == 9.9
    assert rover.y == 10.0

    assert recorded_missions == ["SUCCESS"]

def test_navigate_to_goal_records_failed_movement(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: {"angle": 0, "safe": True}
    )

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        lambda candidate: False
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0
    )

    assert result is False

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1
    assert rover.completed_missions == 0

    assert rover.navigation_steps == 1
    assert rover.failed_movements == 1

    assert rover.normal_movements == 0
    assert rover.successful_movements == 0
    assert rover.recovery_movements == 0

    assert recorded_missions == ["FAILED"]




def test_navigate_to_goal_fails_after_maximum_steps(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: {"angle": 0, "safe": True}
    )

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        lambda candidate: True
    )

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: False
    )

    distances = iter([
        10.0,       # Initial goal distance
        10.0, 9.9,  # Step 1
        9.9, 9.8,   # Step 2
        9.8, 9.7    # Step 3
    ])

    monkeypatch.setattr(
        rover,
        "calculate_goal_distance",
        lambda *args: next(distances)
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0,
        max_steps=3
    )

    assert result is False

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1
    assert rover.completed_missions == 0

    assert rover.navigation_steps == 3
    assert rover.normal_movements == 3
    assert rover.successful_movements == 3

    assert rover.failed_movements == 0
    assert rover.recovery_movements == 0

    assert recorded_missions == ["FAILED"]


def test_navigate_to_goal_fails_when_rover_is_stuck(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: {"angle": 0, "safe": True}
    )

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        lambda candidate: True
    )

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: False
    )

    monkeypatch.setattr(
        rover,
        "calculate_goal_distance",
        lambda *args: 10.0
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0,
        max_steps=10
    )

    assert result is False

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1
    assert rover.completed_missions == 0

    assert rover.navigation_steps == 2
    assert rover.normal_movements == 2
    assert rover.successful_movements == 2

    assert rover.failed_movements == 0
    assert rover.recovery_movements == 0

    assert recorded_missions == ["FAILED"]


def test_navigate_to_goal_continues_after_successful_recovery(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    planning_calls = []

    def mock_planning(*args):
        planning_calls.append(args)

        if len(planning_calls) == 1:
            return None

        return {"angle": 0, "safe": True}

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        mock_planning
    )

    recovery_calls = []

    def mock_recovery(**kwargs):
        recovery_calls.append(kwargs)
        rover.x = 9.5
        rover.y = 10.0
        return True

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        mock_recovery
    )

    def mock_execution(candidate):
        rover.x = 9.9
        rover.y = 10.0
        return True

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        mock_execution
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0,
        tolerance=0.3
    )

    assert result is True

    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0

    assert rover.recovery_movements == 1
    assert rover.normal_movements == 1
    assert rover.successful_movements == 2
    assert rover.failed_movements == 0

    assert len(recovery_calls) == 1
    assert len(planning_calls) == 2

    assert recorded_missions == ["SUCCESS"]



def test_navigate_to_goal_recovery_resets_stuck_counter(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: False
    )

    planning_calls = []

    def mock_planning(*args):
        planning_calls.append(args)

        if len(planning_calls) == 1:
            return {"angle": 0, "safe": True}

        return None

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        mock_planning
    )

    recovery_calls = []

    def mock_recovery(**kwargs):
        recovery_calls.append(kwargs)
        return True

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        mock_recovery
    )

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        lambda candidate: True
    )

    distances = iter([
        10.0,       # Initial goal distance

        10.0, 10.0, # Normal movement: no progress

        10.0, 9.9,  # Recovery 1: sufficient progress

        9.9, 9.9,   # Recovery 2: insufficient progress

        9.9, 9.9    # Recovery 3: insufficient progress
    ])

    monkeypatch.setattr(
        rover,
        "calculate_goal_distance",
        lambda *args: next(distances)
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0,
        max_steps=10
    )

    assert result is False

    assert len(planning_calls) == 4
    assert len(recovery_calls) == 3

    assert rover.navigation_steps == 4

    assert rover.normal_movements == 1
    assert rover.recovery_movements == 3
    assert rover.successful_movements == 4
    assert rover.failed_movements == 0

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1


def test_navigate_to_goal_fails_after_recovery_makes_no_progress(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: False
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: None
    )

    recovery_calls = []

    def mock_recovery(**kwargs):
        recovery_calls.append(kwargs)
        return True

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        mock_recovery
    )

    distances = iter([
        10.0,       # Initial distance
        10.0, 10.0, # Recovery 1: no progress
        10.0, 10.0  # Recovery 2: no progress
    ])

    monkeypatch.setattr(
        rover,
        "calculate_goal_distance",
        lambda *args: next(distances)
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0,
        max_steps=10
    )

    assert result is False

    assert len(recovery_calls) == 2

    assert rover.navigation_steps == 2
    assert rover.recovery_movements == 2
    assert rover.successful_movements == 2

    assert rover.normal_movements == 0
    assert rover.failed_movements == 0

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1
    assert rover.completed_missions == 0

    assert recorded_missions == ["FAILED"]


def test_navigate_to_goal_limits_step_to_remaining_distance(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: False
    )

    planning_calls = []

    def mock_planning(distance, goal_x, goal_y):
        planning_calls.append((distance, goal_x, goal_y))
        return None

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        mock_planning
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: False
    )

    monkeypatch.setattr(
        rover,
        "calculate_goal_distance",
        lambda *args: 1.5
    )

    result = rover.navigate_to_goal(
        goal_x=3.5,
        goal_y=2.0,
        step_distance=3.0,
        max_steps=5
    )

    assert result is False

    assert len(planning_calls) == 1

    planned_distance, planned_goal_x, planned_goal_y = planning_calls[0]

    assert planned_distance == 1.5
    assert planned_goal_x == 3.5
    assert planned_goal_y == 2.0

    assert rover.navigation_steps == 1
    assert rover.failed_movements == 1
    assert rover.mission_status == "FAILED"




def test_navigate_to_goal_resets_previous_mission_diagnostics(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)

    rover.navigation_steps = 12
    rover.normal_movements = 8
    rover.recovery_movements = 3
    rover.successful_movements = 11
    rover.failed_movements = 1
    rover.total_distance_travelled = 45.5
    rover.minimum_obstacle_clearance = 0.25
    rover.mission_status = "FAILED"

    recorded_missions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_missions.append(rover.mission_status)
    )

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: True
    )

    result = rover.navigate_to_goal(
        goal_x=5.1,
        goal_y=5.0
    )

    assert result is True

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0
    assert rover.successful_movements == 0
    assert rover.failed_movements == 0

    assert rover.total_distance_travelled == 0.0
    assert rover.minimum_obstacle_clearance == float("inf")

    assert rover.initial_goal_distance == pytest.approx(0.1)
    assert rover.last_goal_x == 5.1
    assert rover.last_goal_y == 5.0

    assert rover.mission_status == "SUCCESS"
    assert recorded_missions == ["SUCCESS"]


def test_navigate_to_goal_preserves_diagnostics_on_emergency_stop(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)
    rover.emergency_stop = True

    recorded_missions = []

    def mock_record_mission():
        recorded_missions.append({
            "status": rover.mission_status,
            "navigation_steps": rover.navigation_steps,
            "distance": rover.total_distance_travelled
        })

    monkeypatch.setattr(
        rover,
        "record_mission",
        mock_record_mission
    )

    rover.navigation_steps = 7
    rover.total_distance_travelled = 15.0

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0
    )

    assert result is False

    # Mission initialization resets previous diagnostics.
    assert rover.navigation_steps == 0
    assert rover.total_distance_travelled == 0.0

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1

    assert recorded_missions == [
        {
            "status": "FAILED",
            "navigation_steps": 0,
            "distance": 0.0
        }
    ]


def test_navigate_to_goal_increments_mission_number_across_missions(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)

    recorded_numbers = []

    def mock_record_mission():
        recorded_numbers.append(rover.total_missions)

    monkeypatch.setattr(
        rover,
        "record_mission",
        mock_record_mission
    )

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: True
    )

    first_result = rover.navigate_to_goal(
        goal_x=5.1,
        goal_y=5.0
    )

    second_result = rover.navigate_to_goal(
        goal_x=5.2,
        goal_y=5.0
    )

    assert first_result is True
    assert second_result is True

    assert rover.total_missions == 2
    assert rover.completed_missions == 2
    assert rover.failed_missions == 0

    assert recorded_numbers == [1, 2]


def test_navigate_to_goal_counts_consecutive_failed_missions(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)
    rover.emergency_stop = True

    recorded_numbers = []

    def mock_record_mission():
        recorded_numbers.append(rover.total_missions)

    monkeypatch.setattr(
        rover,
        "record_mission",
        mock_record_mission
    )

    first_result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0
    )

    second_result = rover.navigate_to_goal(
        goal_x=12.0,
        goal_y=12.0
    )

    assert first_result is False
    assert second_result is False

    assert rover.total_missions == 2
    assert rover.failed_missions == 2
    assert rover.completed_missions == 0

    assert recorded_numbers == [1, 2]

    assert rover.mission_status == "FAILED"


@pytest.mark.parametrize(
    "emergency_stop,goal_reached,expected_result,expected_status",
    [
        (True, False, False, "FAILED"),
        (False, True, True, "SUCCESS"),
    ]
)
def test_navigate_to_goal_records_terminal_outcome_once(
    monkeypatch,
    emergency_stop,
    goal_reached,
    expected_result,
    expected_status
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)
    rover.emergency_stop = emergency_stop

    record_calls = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: record_calls.append(rover.mission_status)
    )

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: goal_reached
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0
    )

    assert result is expected_result
    assert rover.mission_status == expected_status

    assert len(record_calls) == 1
    assert record_calls == [expected_status]

    assert rover.total_missions == 1

def test_navigate_to_goal_emergency_stop_blocks_all_navigation_actions(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)
    rover.emergency_stop = True

    navigation_actions = []

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: navigation_actions.append("planning")
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: navigation_actions.append("recovery")
    )

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        lambda candidate: navigation_actions.append("execution")
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=10.0
    )

    assert result is False
    assert rover.mission_status == "FAILED"

    assert navigation_actions == []

    assert rover.x == 2.0
    assert rover.y == 2.0

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0


def test_navigate_to_goal_uses_configured_step_distance(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    planning_calls = []

    def mock_planning(distance, goal_x, goal_y):
        planning_calls.append((distance, goal_x, goal_y))
        return None

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        mock_planning
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: False
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    result = rover.navigate_to_goal(
        goal_x=12.0,
        goal_y=2.0,
        step_distance=2.5
    )

    assert result is False

    assert len(planning_calls) == 1

    distance, goal_x, goal_y = planning_calls[0]

    assert distance == 2.5
    assert goal_x == 12.0
    assert goal_y == 2.0

    assert rover.navigation_steps == 1
    assert rover.mission_status == "FAILED"


def test_navigate_to_goal_respects_custom_tolerance(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    result = rover.navigate_to_goal(
        goal_x=5.4,
        goal_y=5.0,
        tolerance=0.5
    )

    assert result is True

    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0

    assert rover.x == 5.0
    assert rover.y == 5.0

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0


def test_navigate_to_goal_does_not_overshoot_goal(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    planning_calls = []

    def mock_planning(distance, goal_x, goal_y):
        planning_calls.append(distance)
        return None

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        mock_planning
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: False
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    result = rover.navigate_to_goal(
        goal_x=3.0,
        goal_y=2.0,
        step_distance=3.0
    )

    assert result is False

    assert planning_calls == [1.0]

    assert rover.x == 2.0
    assert rover.y == 2.0

    assert rover.mission_status == "FAILED"


def test_navigate_to_goal_records_completion_without_moving_rover(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=4.0, y=6.0)

    recorded_positions = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_positions.append((rover.x, rover.y))
    )

    result = rover.navigate_to_goal(
        goal_x=4.2,
        goal_y=6.0,
        tolerance=0.5
    )

    assert result is True

    assert recorded_positions == [(4.0, 6.0)]

    assert rover.x == 4.0
    assert rover.y == 6.0

    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0


def test_navigate_to_goal_skips_planning_when_goal_already_reached(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)

    planning_calls = []
    recovery_calls = []

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args, **kwargs: planning_calls.append(args)
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: recovery_calls.append(kwargs)
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    result = rover.navigate_to_goal(
        goal_x=5.1,
        goal_y=5.0,
        tolerance=0.5
    )

    assert result is True

    assert planning_calls == []
    assert recovery_calls == []

    assert rover.navigation_steps == 0
    assert rover.mission_status == "SUCCESS"


def test_navigate_to_goal_failed_recovery_records_failure_once(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recorded_statuses = []

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args, **kwargs: None
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: False
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_statuses.append(rover.mission_status)
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is False

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1
    assert rover.completed_missions == 0

    assert recorded_statuses == ["FAILED"]

    assert rover.failed_movements == 1
    assert rover.successful_movements == 0


def test_navigate_to_goal_emergency_stop_overrides_goal_completion(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)
    rover.emergency_stop = True

    recorded_statuses = []

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_statuses.append(rover.mission_status)
    )

    result = rover.navigate_to_goal(
        goal_x=5.0,
        goal_y=5.0
    )

    assert result is False

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1
    assert rover.completed_missions == 0

    assert recorded_statuses == ["FAILED"]

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0



def test_navigate_to_goal_stops_after_max_steps(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    recovery_calls = []
    recorded_statuses = []

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: False
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args, **kwargs: None
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: recovery_calls.append(kwargs) or True
    )

    distances = iter([
        8.0,              # Initial goal distance

        8.0, 7.9,         # Step 1: 0.1 m progress
        7.9, 7.8,         # Step 2: 0.1 m progress
        7.8, 7.7          # Step 3: 0.1 m progress
    ])

    monkeypatch.setattr(
        rover,
        "calculate_goal_distance",
        lambda *args, **kwargs: next(distances)
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_statuses.append(rover.mission_status)
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0,
        max_steps=3
    )

    assert result is False

    assert len(recovery_calls) == 3

    assert rover.navigation_steps == 3
    assert rover.recovery_movements == 3
    assert rover.successful_movements == 3

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1

    assert recorded_statuses == ["FAILED"]


def test_navigate_to_goal_zero_max_steps_performs_no_navigation(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    planning_calls = []
    recovery_calls = []
    recorded_statuses = []

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args, **kwargs: planning_calls.append(args)
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: recovery_calls.append(kwargs)
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_statuses.append(rover.mission_status)
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0,
        max_steps=0
    )

    assert result is False

    assert planning_calls == []
    assert recovery_calls == []

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0

    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.failed_missions == 1

    assert recorded_statuses == ["FAILED"]


def test_navigate_to_goal_exact_position_completes_immediately(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=7.0, y=4.0, theta=90.0)

    planning_calls = []
    recovery_calls = []
    recorded_statuses = []

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args, **kwargs: planning_calls.append(args)
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda **kwargs: recovery_calls.append(kwargs)
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: recorded_statuses.append(rover.mission_status)
    )

    result = rover.navigate_to_goal(
        goal_x=7.0,
        goal_y=4.0
    )

    assert result is True

    assert rover.x == 7.0
    assert rover.y == 4.0
    assert rover.theta == 90.0

    assert planning_calls == []
    assert recovery_calls == []

    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0

    assert rover.mission_status == "SUCCESS"
    assert recorded_statuses == ["SUCCESS"]






def test_navigate_to_goal_rejects_negative_max_steps(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    original_status = rover.mission_status

    with pytest.raises(
        ValueError,
        match="max_steps cannot be negative"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=2.0,
            max_steps=-1
        )

    assert rover.mission_status == original_status
    assert rover.total_missions == 0


@pytest.mark.parametrize(
    "invalid_max_steps",
    [2.5, "3", None, True]
)
def test_navigate_to_goal_rejects_non_integer_max_steps(
    monkeypatch,
    invalid_max_steps
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        TypeError,
        match="max_steps must be an integer"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=2.0,
            max_steps=invalid_max_steps
        )

    assert rover.mission_status == "NOT STARTED"
    assert rover.total_missions == 0



@pytest.mark.parametrize(
    "goal_x, goal_y",
    [
        ("5", 2.0),
        (2.0, None),
        (True, 2.0),
        (2.0, False),
    ]
)
def test_navigate_to_goal_rejects_non_numeric_coordinates(
    monkeypatch,
    goal_x,
    goal_y
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        TypeError,
        match="Goal coordinates must be numeric"
    ):
        rover.navigate_to_goal(goal_x, goal_y)

    assert rover.mission_status == "NOT STARTED"
    assert rover.total_missions == 0


@pytest.mark.parametrize(
    "goal_x, goal_y",
    [
        (float("nan"), 2.0),
        (2.0, float("inf")),
        (float("-inf"), 2.0),
    ]
)
def test_navigate_to_goal_rejects_non_finite_coordinates(
    monkeypatch,
    goal_x,
    goal_y
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        ValueError,
        match="Goal coordinates must be finite"
    ):
        rover.navigate_to_goal(goal_x, goal_y)

    assert rover.mission_status == "NOT STARTED"
    assert rover.total_missions == 0


@pytest.mark.parametrize(
    "invalid_tolerance",
    ["0.5", None, True]
)
def test_navigate_to_goal_rejects_non_numeric_tolerance(
    monkeypatch,
    invalid_tolerance
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        TypeError,
        match="tolerance must be numeric"
    ):
        rover.navigate_to_goal(
            10.0,
            2.0,
            tolerance=invalid_tolerance
        )

    assert rover.mission_status == "NOT STARTED"
    assert rover.total_missions == 0


@pytest.mark.parametrize(
    "invalid_tolerance",
    [-0.1, float("nan"), float("inf"), float("-inf")]
)
def test_navigate_to_goal_rejects_invalid_tolerance_values(
    monkeypatch,
    invalid_tolerance
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        ValueError,
        match="tolerance"
    ):
        rover.navigate_to_goal(
            10.0,
            2.0,
            tolerance=invalid_tolerance
        )

    assert rover.mission_status == "NOT STARTED"
    assert rover.total_missions == 0


@pytest.mark.parametrize(
    "invalid_step_distance",
    ["2.0", None, True]
)
def test_navigate_to_goal_rejects_non_numeric_step_distance(
    monkeypatch,
    invalid_step_distance
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        TypeError,
        match="step_distance must be numeric"
    ):
        rover.navigate_to_goal(
            10.0,
            2.0,
            step_distance=invalid_step_distance
        )

    assert rover.mission_status == "NOT STARTED"
    assert rover.total_missions == 0


@pytest.mark.parametrize(
    "invalid_step_distance",
    [0, -1.0, float("nan"), float("inf"), float("-inf")]
)
def test_navigate_to_goal_rejects_invalid_step_distance_values(
    monkeypatch,
    invalid_step_distance
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        ValueError,
        match="step_distance"
    ):
        rover.navigate_to_goal(
            10.0,
            2.0,
            step_distance=invalid_step_distance
        )

    assert rover.mission_status == "NOT STARTED"
    assert rover.total_missions == 0



@pytest.mark.parametrize(
    "goal_x, goal_y, step_distance, tolerance",
    [
        (10, 5, 2, 0),
        (10.5, 5.5, 2.5, 0.3),
        (-5, -3, 1, 0.5),
    ]
)
def test_navigate_to_goal_accepts_valid_numeric_parameters(
    monkeypatch,
    goal_x,
    goal_y,
    step_distance,
    tolerance
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    planning_calls = []

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: True
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args, **kwargs: planning_calls.append(args)
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    result = rover.navigate_to_goal(
        goal_x,
        goal_y,
        step_distance=step_distance,
        tolerance=tolerance
    )

    assert result is True
    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1
    assert planning_calls == []


@pytest.mark.parametrize(
    "initial_x, initial_y",
    [
        (float("nan"), 2.0),
        (2.0, float("inf")),
        (float("-inf"), 2.0),
    ]
)
def test_navigate_to_goal_rejects_non_finite_rover_position(
    monkeypatch,
    initial_x,
    initial_y
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=initial_x, y=initial_y)

    with pytest.raises(
        ValueError,
        match="Rover position must be finite"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=2.0
        )

    assert rover.total_missions == 0
    assert rover.mission_status == "NOT STARTED"


@pytest.mark.parametrize(
    "invalid_heading",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ]
)
def test_navigate_to_goal_rejects_non_finite_rover_heading(
    monkeypatch,
    invalid_heading
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0, theta=invalid_heading)

    with pytest.raises(
        ValueError,
        match="Rover heading must be finite"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=2.0
        )

    assert rover.total_missions == 0
    assert rover.mission_status == "NOT STARTED"



def test_navigate_to_goal_accepts_negative_goal_coordinates(monkeypatch):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=-2.0, y=-3.0)

    planning_calls = []

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args, **kwargs: True
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args, **kwargs: planning_calls.append(args)
    )

    monkeypatch.setattr(
        rover,
        "record_mission",
        lambda: None
    )

    result = rover.navigate_to_goal(
        goal_x=-10.0,
        goal_y=-8.0
    )

    assert result is True

    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1

    assert rover.x == -2.0
    assert rover.y == -3.0

    assert planning_calls == []



def test_navigate_to_goal_validation_preserves_existing_rover_state(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=3.0, y=4.0, theta=90.0)

    rover.navigation_steps = 5
    rover.normal_movements = 3
    rover.recovery_movements = 2
    rover.successful_movements = 5
    rover.failed_movements = 1
    rover.total_distance_travelled = 12.5
    rover.mission_status = "RUNNING"

    original_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.navigation_steps,
        rover.normal_movements,
        rover.recovery_movements,
        rover.successful_movements,
        rover.failed_movements,
        rover.total_distance_travelled,
        rover.mission_status,
        rover.total_missions,
    )

    with pytest.raises(
        ValueError,
        match="tolerance cannot be negative"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=4.0,
            tolerance=-0.5
        )

    current_state = (
        rover.x,
        rover.y,
        rover.theta,
        rover.navigation_steps,
        rover.normal_movements,
        rover.recovery_movements,
        rover.successful_movements,
        rover.failed_movements,
        rover.total_distance_travelled,
        rover.mission_status,
        rover.total_missions,
    )

    assert current_state == original_state



@pytest.mark.parametrize(
    "arguments, expected_exception, expected_message",
    [
        (
            {"max_steps": -1, "tolerance": -0.5},
            ValueError,
            "max_steps cannot be negative"
        ),
        (
            {"max_steps": 2.5, "tolerance": -0.5},
            TypeError,
            "max_steps must be an integer"
        ),
        (
            {"goal_x": float("nan"), "tolerance": -0.5},
            ValueError,
            "Goal coordinates must be finite"
        ),
        (
            {"tolerance": -0.5, "step_distance": 0},
            ValueError,
            "tolerance cannot be negative"
        ),
    ]
)
def test_navigate_to_goal_rejects_invalid_arguments_in_order(
    monkeypatch,
    arguments,
    expected_exception,
    expected_message
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        expected_exception,
        match=expected_message
    ):
        call_arguments = {
            "goal_x": 10.0,
            "goal_y": 2.0,
        }

        call_arguments.update(arguments)

        rover.navigate_to_goal(**call_arguments)

    assert rover.mission_status == "NOT STARTED"
    assert rover.total_missions == 0



@pytest.mark.parametrize(
    "arguments",
    [
        {"goal_x": True},
        {"goal_y": False},
        {"tolerance": True},
        {"step_distance": False},
    ]
)
def test_navigate_to_goal_rejects_boolean_numeric_arguments(
    monkeypatch,
    arguments
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    call_arguments = {
        "goal_x": 10.0,
        "goal_y": 2.0,
        "tolerance": 0.3,
        "step_distance": 3.0,
    }

    call_arguments.update(arguments)

    with pytest.raises(TypeError):
        rover.navigate_to_goal(**call_arguments)

    assert rover.mission_status == "NOT STARTED"
    assert rover.navigation_steps == 0


@pytest.mark.parametrize(
    "step_distance",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ]
)
def test_navigate_to_goal_rejects_non_finite_step_distance(
    monkeypatch,
    step_distance
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        ValueError,
        match="step_distance must be finite"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=2.0,
            step_distance=step_distance
        )

    assert rover.mission_status == "NOT STARTED"
    assert rover.navigation_steps == 0
    assert rover.x == 2.0
    assert rover.y == 2.0


@pytest.mark.parametrize(
    "tolerance",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ]
)
def test_navigate_to_goal_rejects_non_finite_tolerance(
    monkeypatch,
    tolerance
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        ValueError,
        match="tolerance must be finite"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=2.0,
            tolerance=tolerance
        )

    assert rover.mission_status == "NOT STARTED"
    assert rover.navigation_steps == 0
    assert rover.x == 2.0
    assert rover.y == 2.0


@pytest.mark.parametrize(
    "coordinate",
    ["goal_x", "goal_y"]
)
@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ]
)
def test_navigate_to_goal_rejects_non_finite_goal_coordinates(
    monkeypatch,
    coordinate,
    value
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    call_arguments = {
        "goal_x": 10.0,
        "goal_y": 2.0,
    }
    call_arguments[coordinate] = value

    with pytest.raises(
        ValueError,
        match="Goal coordinates must be finite"
    ):
        rover.navigate_to_goal(**call_arguments)

    assert rover.mission_status == "NOT STARTED"
    assert rover.navigation_steps == 0
    assert rover.x == 2.0
    assert rover.y == 2.0


def test_navigate_to_goal_accepts_zero_tolerance(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )
    monkeypatch.setattr(
        Rover,
        "record_mission",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)

    result = rover.navigate_to_goal(
        goal_x=5.0,
        goal_y=5.0,
        tolerance=0.0
    )

    assert result is True
    assert rover.mission_status == "SUCCESS"
    assert rover.completed_missions == 1
    assert rover.x == 5.0
    assert rover.y == 5.0
    assert rover.navigation_steps == 0



@pytest.mark.parametrize(
    "step_distance",
    [0.0, -0.0, -0.1]
)
def test_navigate_to_goal_rejects_non_positive_step_distance(
    monkeypatch,
    step_distance
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    with pytest.raises(
        ValueError,
        match="step_distance must be greater than zero"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=2.0,
            step_distance=step_distance
        )

    assert rover.mission_status == "NOT STARTED"
    assert rover.navigation_steps == 0
    assert rover.x == 2.0
    assert rover.y == 2.0


def test_navigate_to_goal_zero_max_steps_performs_no_navigation(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )
    monkeypatch.setattr(
        Rover,
        "record_mission",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: pytest.fail("Path planning must not run")
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda *args, **kwargs: pytest.fail("Recovery must not run")
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0,
        max_steps=0
    )

    assert result is False
    assert rover.mission_status == "FAILED"
    assert rover.navigation_steps == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0
    assert rover.x == 2.0
    assert rover.y == 2.0


def test_navigate_to_goal_validates_arguments_before_emergency_stop(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)
    rover.emergency_stop = True

    with pytest.raises(
        ValueError,
        match="tolerance cannot be negative"
    ):
        rover.navigate_to_goal(
            goal_x=10.0,
            goal_y=2.0,
            tolerance=-0.5
        )

    assert rover.emergency_stop is True
    assert rover.mission_status == "NOT STARTED"
    assert rover.navigation_steps == 0
    assert rover.x == 2.0
    assert rover.y == 2.0


def test_navigate_to_goal_records_successful_mission_exactly_once(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    recorded_missions = []

    monkeypatch.setattr(
        Rover,
        "record_mission",
        lambda self: recorded_missions.append(
            self.mission_status
        )
    )

    rover = Rover(x=5.0, y=5.0)

    result = rover.navigate_to_goal(
        goal_x=5.0,
        goal_y=5.0
    )

    assert result is True
    assert rover.mission_status == "SUCCESS"
    assert recorded_missions == ["SUCCESS"]
    assert len(recorded_missions) == 1


def test_navigate_to_goal_records_failed_mission_exactly_once(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    recorded_missions = []

    monkeypatch.setattr(
        Rover,
        "record_mission",
        lambda self: recorded_missions.append(
            self.mission_status
        )
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: None
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda *args, **kwargs: False
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is False
    assert rover.mission_status == "FAILED"
    assert recorded_missions == ["FAILED"]
    assert len(recorded_missions) == 1
    assert rover.failed_missions == 1
    assert rover.total_missions == 1


def test_navigate_to_goal_records_emergency_stop_once(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )

    recorded_missions = []

    monkeypatch.setattr(
        Rover,
        "record_mission",
        lambda self: recorded_missions.append(
            self.mission_status
        )
    )

    rover = Rover(x=2.0, y=2.0)
    rover.emergency_stop = True

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is False
    assert rover.mission_status == "FAILED"
    assert recorded_missions == ["FAILED"]
    assert len(recorded_missions) == 1
    assert rover.failed_missions == 1
    assert rover.total_missions == 1
    assert rover.emergency_stop is True


def test_navigate_to_goal_success_updates_mission_counters(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )
    monkeypatch.setattr(
        Rover,
        "record_mission",
        lambda self: None
    )

    rover = Rover(x=5.0, y=5.0)

    result = rover.navigate_to_goal(
        goal_x=5.0,
        goal_y=5.0
    )

    assert result is True
    assert rover.mission_status == "SUCCESS"

    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0

    assert rover.successful_movements == 0
    assert rover.failed_movements == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0


def test_navigate_to_goal_failed_recovery_updates_mission_counters(
    monkeypatch
):
    monkeypatch.setattr(
        Rover,
        "load_mission_history",
        lambda self: None
    )
    monkeypatch.setattr(
        Rover,
        "record_mission",
        lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: None
    )
    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda *args, **kwargs: False
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is False
    assert rover.mission_status == "FAILED"

    assert rover.total_missions == 1
    assert rover.completed_missions == 0
    assert rover.failed_missions == 1

    assert rover.failed_movements == 1
    assert rover.successful_movements == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0

def test_navigate_to_goal_normal_movement_updates_counters(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    monkeypatch.setattr(
        Rover, "record_mission", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    goal_checks = iter([False, True])

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args: next(goal_checks)
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: {"angle": 0, "safe": True}
    )

    def successful_movement(candidate):
        rover.x = 3.0
        return True

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        successful_movement
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is True
    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0
    assert rover.normal_movements == 1
    assert rover.recovery_movements == 0
    assert rover.successful_movements == 1
    assert rover.failed_movements == 0


def test_navigate_to_goal_execution_failure_updates_counters(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    monkeypatch.setattr(
        Rover, "record_mission", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    goal_checks = iter([False, True])

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args: next(goal_checks)
    )

    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: {"angle": 0, "safe": True}
    )

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        lambda candidate: False
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is False
    assert rover.mission_status == "FAILED"
    assert rover.total_missions == 1
    assert rover.completed_missions == 0
    assert rover.failed_missions == 1
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 0
    assert rover.successful_movements == 0
    assert rover.failed_movements == 1


def test_navigate_to_goal_successful_recovery_updates_counters(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    monkeypatch.setattr(
        Rover, "record_mission", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    goal_checks = iter([False, True])

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args: next(goal_checks)
    )
    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: None
    )

    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda *args, **kwargs: True
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is True
    assert rover.mission_status == "SUCCESS"
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0
    assert rover.normal_movements == 0
    assert rover.recovery_movements == 1
    assert rover.successful_movements == 1
    assert rover.failed_movements == 0



def test_execute_candidate_path_rejects_emergency_stop(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)
    rover.emergency_stop = True

    monkeypatch.setattr(
        rover,
        "is_path_fully_safe",
        lambda *args: pytest.fail("Safety check must not run")
    )

    result = rover.execute_candidate_path(
        {"end_x": 3.0, "end_y": 2.0, "safe": True}
    )

    assert result is False
    assert rover.x == 2.0
    assert rover.y == 2.0
    assert rover.path_x == [2.0]
    assert rover.path_y == [2.0]


def test_execute_candidate_path_rejects_none_candidate(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    result = rover.execute_candidate_path(None)

    assert result is False
    assert rover.x == 2.0
    assert rover.y == 2.0
    assert rover.path_x == [2.0]
    assert rover.path_y == [2.0]


def test_execute_candidate_path_rejects_unsafe_path(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover,
        "is_path_fully_safe",
        lambda *args: False
    )

    monkeypatch.setattr(
        rover,
        "steer_to_heading",
        lambda *args: pytest.fail("Rover must not steer")
    )

    monkeypatch.setattr(
        rover,
        "move_forward",
        lambda *args: pytest.fail("Rover must not move")
    )

    result = rover.execute_candidate_path(
        {"end_x": 3.0, "end_y": 2.0, "safe": True}
    )

    assert result is False
    assert rover.x == 2.0
    assert rover.y == 2.0
    assert rover.path_x == [2.0]
    assert rover.path_y == [2.0]


def test_execute_candidate_path_detects_failed_movement(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover,
        "is_path_fully_safe",
        lambda *args: True
    )

    monkeypatch.setattr(
        rover,
        "steer_to_heading",
        lambda *args: True
    )

    monkeypatch.setattr(
        rover,
        "move_forward",
        lambda distance: None
    )

    result = rover.execute_candidate_path(
        {"end_x": 3.0, "end_y": 2.0, "safe": True}
    )

    assert result is False
    assert rover.x == 2.0
    assert rover.y == 2.0
    assert rover.path_x == [2.0]
    assert rover.path_y == [2.0]
    assert rover.total_distance_travelled == 0.0


def test_execute_candidate_path_rejects_steering_failure(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover, "is_path_fully_safe", lambda *args: True
    )

    monkeypatch.setattr(
        rover, "steer_to_heading", lambda *args: False
    )

    monkeypatch.setattr(
        rover,
        "move_forward",
        lambda *args: pytest.fail("Movement must not occur")
    )

    result = rover.execute_candidate_path(
        {"end_x": 3.0, "end_y": 2.0, "safe": True}
    )

    assert result is False
    assert rover.x == 2.0
    assert rover.y == 2.0
    assert rover.total_distance_travelled == 0.0


def test_execute_candidate_path_rejects_incomplete_movement(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover, "is_path_fully_safe", lambda *args: True
    )

    monkeypatch.setattr(
        rover, "steer_to_heading", lambda *args: True
    )

    def incomplete_movement(distance):
        rover.x = 2.5

    monkeypatch.setattr(
        rover, "move_forward", incomplete_movement
    )

    result = rover.execute_candidate_path(
        {"end_x": 3.0, "end_y": 2.0, "safe": True}
    )

    assert result is False
    assert rover.x == 2.5
    assert rover.y == 2.0
    assert rover.total_distance_travelled == 0.0


def test_execute_candidate_path_accepts_exact_destination(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover, "is_path_fully_safe", lambda *args: True
    )

    monkeypatch.setattr(
        rover, "steer_to_heading", lambda *args: True
    )

    def complete_movement(distance):
        rover.x = 3.0
        rover.y = 2.0

    monkeypatch.setattr(
        rover, "move_forward", complete_movement
    )

    result = rover.execute_candidate_path(
        {"end_x": 3.0, "end_y": 2.0, "safe": True}
    )

    assert result is True
    assert rover.x == 3.0
    assert rover.y == 2.0
    assert rover.total_distance_travelled == pytest.approx(1.0)


def test_execute_candidate_path_updates_actual_distance(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    rover.total_distance_travelled = 5.0

    monkeypatch.setattr(
        rover, "is_path_fully_safe", lambda *args: True
    )

    monkeypatch.setattr(
        rover, "steer_to_heading", lambda *args: True
    )

    def complete_movement(distance):
        rover.x = 3.0
        rover.y = 2.0

    monkeypatch.setattr(
        rover, "move_forward", complete_movement
    )

    result = rover.execute_candidate_path(
        {"end_x": 3.0, "end_y": 2.0, "safe": True}
    )

    assert result is True
    assert rover.total_distance_travelled == pytest.approx(6.0)



def test_successful_recovery_does_not_count_as_normal_movement(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    monkeypatch.setattr(
        Rover, "record_mission", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    goal_checks = iter([False, True])

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args: next(goal_checks)
    )
    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: None
    )
    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda *args, **kwargs: True
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is True
    assert rover.recovery_movements == 1
    assert rover.normal_movements == 0
    assert rover.successful_movements == 1
    assert rover.failed_movements == 0


def test_failed_recovery_does_not_count_as_successful_movement(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )
    monkeypatch.setattr(
        Rover, "record_mission", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover,
        "has_reached_goal",
        lambda *args: False
    )
    monkeypatch.setattr(
        rover,
        "plan_goal_directed_path",
        lambda *args: None
    )
    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda *args, **kwargs: False
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is False
    assert rover.recovery_movements == 0
    assert rover.normal_movements == 0
    assert rover.successful_movements == 0
    assert rover.failed_movements == 1


def test_failed_movement_preserves_total_distance(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    rover = Rover(x=2.0, y=2.0)
    rover.total_distance_travelled = 4.5

    monkeypatch.setattr(
        rover, "is_path_fully_safe", lambda *args: True
    )
    monkeypatch.setattr(
        rover, "steer_to_heading", lambda *args: True
    )
    monkeypatch.setattr(
        rover, "move_forward", lambda distance: None
    )

    result = rover.execute_candidate_path(
        {"end_x": 3.0, "end_y": 2.0, "safe": True}
    )

    assert result is False
    assert rover.total_distance_travelled == 4.5


def test_recovery_failure_records_consistent_terminal_counters(
    monkeypatch
):
    monkeypatch.setattr(
        Rover, "load_mission_history", lambda self: None
    )

    recorded = []

    monkeypatch.setattr(
        Rover,
        "record_mission",
        lambda self: recorded.append({
            "status": self.mission_status,
            "total": self.total_missions,
            "failed": self.failed_missions,
            "successful_movements": self.successful_movements,
            "failed_movements": self.failed_movements,
        })
    )

    rover = Rover(x=2.0, y=2.0)

    monkeypatch.setattr(
        rover, "has_reached_goal", lambda *args: False
    )
    monkeypatch.setattr(
        rover, "plan_goal_directed_path", lambda *args: None
    )
    monkeypatch.setattr(
        rover,
        "attempt_recovery",
        lambda *args, **kwargs: False
    )

    result = rover.navigate_to_goal(
        goal_x=10.0,
        goal_y=2.0
    )

    assert result is False
    assert recorded == [{
        "status": "FAILED",
        "total": 1,
        "failed": 1,
        "successful_movements": 0,
        "failed_movements": 1,
    }]


# ============================================================
# PHASE 25 — SECTION 3: MISSION HISTORY AND DATA INTEGRITY
# ============================================================

def _make_history_test_rover(monkeypatch):
    """Create a rover without loading real mission history."""
    with monkeypatch.context() as patch:
        patch.setattr(
            Rover,
            "load_mission_history",
            lambda self, filename="data/rover_mission_history.json": None
        )
        rover = Rover(obstacles=[])

    return rover

def _valid_mission_record(**overrides):
    """Build a valid mission record, with optional field overrides."""
    mission = {
        "mission_number": 1,
        "status": "SUCCESS",
        "navigation_steps": 4,
        "normal_movements": 3,
        "recovery_movements": 1,
        "successful_movements": 4,
        "failed_movements": 0,
        "distance_travelled": 5.25,
        "minimum_clearance": 1.5
    }
    mission.update(overrides)
    return mission


# ------------------------------------------------------------
# A. record_mission()
# ------------------------------------------------------------

def test_record_mission_creates_complete_record(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.total_missions = 3
    rover.mission_status = "SUCCESS"
    rover.navigation_steps = 5
    rover.normal_movements = 4
    rover.recovery_movements = 1
    rover.successful_movements = 5
    rover.failed_movements = 0
    rover.total_distance_travelled = 8.456
    rover.minimum_obstacle_clearance = 1.234

    exported = []
    monkeypatch.setattr(
        rover,
        "export_mission_history",
        lambda: exported.append(True)
    )

    rover.record_mission()

    assert rover.mission_history == [{
        "mission_number": 3,
        "status": "SUCCESS",
        "navigation_steps": 5,
        "normal_movements": 4,
        "recovery_movements": 1,
        "successful_movements": 5,
        "failed_movements": 0,
        "distance_travelled": 8.46,
        "minimum_clearance": 1.23
    }]

    assert exported == [True]


def test_record_mission_uses_zero_clearance_when_no_clearance_was_measured(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)

    rover.total_missions = 1
    rover.mission_status = "FAILED"
    rover.minimum_obstacle_clearance = math.inf

    monkeypatch.setattr(
        rover,
        "export_mission_history",
        lambda: None
    )

    rover.record_mission()

    assert rover.mission_history[-1]["minimum_clearance"] == 0.0


def test_record_mission_appends_one_record_per_call(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.total_missions = 2
    rover.mission_status = "FAILED"

    monkeypatch.setattr(
        rover,
        "export_mission_history",
        lambda: None
    )

    rover.record_mission()
    rover.record_mission()

    assert len(rover.mission_history) == 2
    assert rover.mission_history[0]["mission_number"] == 2
    assert rover.mission_history[1]["mission_number"] == 2


# ------------------------------------------------------------
# B. validate_mission_record()
# ------------------------------------------------------------

def test_validate_mission_record_accepts_valid_record(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    assert rover.validate_mission_record(
        _valid_mission_record()
    ) is True


def test_validate_mission_record_rejects_non_dictionary(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    assert rover.validate_mission_record([]) is False
    assert rover.validate_mission_record(None) is False


@pytest.mark.parametrize(
    "missing_field",
    [
        "mission_number",
        "status",
        "navigation_steps",
        "normal_movements",
        "recovery_movements",
        "successful_movements",
        "failed_movements",
        "distance_travelled",
        "minimum_clearance"
    ]
)
def test_validate_mission_record_rejects_missing_required_field(
    monkeypatch,
    missing_field
):
    rover = _make_history_test_rover(monkeypatch)

    mission = _valid_mission_record()
    del mission[missing_field]

    assert rover.validate_mission_record(mission) is False


@pytest.mark.parametrize(
    "mission_number",
    [0, -1, 1.5, "1", True, None]
)
def test_validate_mission_record_rejects_invalid_mission_number(
    monkeypatch,
    mission_number
):
    rover = _make_history_test_rover(monkeypatch)

    mission = _valid_mission_record(
        mission_number=mission_number
    )

    assert rover.validate_mission_record(mission) is False


@pytest.mark.parametrize(
    "status",
    ["RUNNING", "COMPLETED", "FAILED ", "", None]
)
def test_validate_mission_record_rejects_unknown_status(
    monkeypatch,
    status
):
    rover = _make_history_test_rover(monkeypatch)

    mission = _valid_mission_record(status=status)

    assert rover.validate_mission_record(mission) is False


@pytest.mark.parametrize(
    "field",
    [
        "navigation_steps",
        "normal_movements",
        "recovery_movements",
        "successful_movements",
        "failed_movements"
    ]
)
@pytest.mark.parametrize(
    "invalid_value",
    [-1, 1.5, "2", True, None]
)
def test_validate_mission_record_rejects_invalid_integer_fields(
    monkeypatch,
    field,
    invalid_value
):
    rover = _make_history_test_rover(monkeypatch)

    mission = _valid_mission_record()
    mission[field] = invalid_value

    assert rover.validate_mission_record(mission) is False


@pytest.mark.parametrize(
    "field",
    ["distance_travelled", "minimum_clearance"]
)
@pytest.mark.parametrize(
    "invalid_value",
    [-1, -0.1, "2.5", True, None, math.nan, math.inf, -math.inf]
)
def test_validate_mission_record_rejects_invalid_numeric_fields(
    monkeypatch,
    field,
    invalid_value
):
    rover = _make_history_test_rover(monkeypatch)

    mission = _valid_mission_record()
    mission[field] = invalid_value

    assert rover.validate_mission_record(mission) is False


# ------------------------------------------------------------
# C. load_mission_history()
# ------------------------------------------------------------

def test_load_mission_history_loads_valid_records_and_rebuilds_counters(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    history = [
        _valid_mission_record(
            mission_number=2,
            status="SUCCESS"
        ),
        _valid_mission_record(
            mission_number=5,
            status="FAILED"
        ),
        _valid_mission_record(
            mission_number=8,
            status="SUCCESS"
        )
    ]

    history_file = tmp_path / "history.json"
    history_file.write_text(json.dumps(history))

    rover.load_mission_history(str(history_file))

    assert rover.mission_history == history
    assert rover.total_missions == 8
    assert rover.completed_missions == 2
    assert rover.failed_missions == 1


def test_load_mission_history_skips_invalid_records(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)


    valid = _valid_mission_record(mission_number=4)
    invalid = _valid_mission_record(mission_number=5, status="RUNNING")

    history_file = tmp_path / "history.json"
    history_file.write_text(json.dumps([valid, invalid]))

    rover.load_mission_history(str(history_file))

    assert rover.mission_history == [valid]
    assert rover.total_missions == 4
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0


def test_load_mission_history_rejects_non_list_file_content(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    history_file = tmp_path / "history.json"
    history_file.write_text(json.dumps({"mission": 1}))

    rover.load_mission_history(str(history_file))

    assert rover.mission_history == []
    assert rover.total_missions == 0
    assert rover.completed_missions == 0
    assert rover.failed_missions == 0


def test_load_mission_history_handles_missing_file(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    missing_file = tmp_path / "missing.json"

    rover.load_mission_history(str(missing_file))

    assert rover.mission_history == []
    assert rover.total_missions == 0
    assert rover.completed_missions == 0
    assert rover.failed_missions == 0


def test_load_mission_history_preserves_existing_state_on_corrupt_json(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    existing = _valid_mission_record(mission_number=7)
    rover.mission_history = [existing]
    rover.total_missions = 7

    history_file = tmp_path / "corrupt.json"
    history_file.write_text("{invalid json")

    rover.load_mission_history(str(history_file))

    assert rover.mission_history == [existing]
    assert rover.total_missions == 7


# ------------------------------------------------------------
# D. export_mission_history()
# ------------------------------------------------------------

def test_export_mission_history_writes_exact_valid_json(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    history = [
        _valid_mission_record(mission_number=1),
        _valid_mission_record(
            mission_number=2,
            status="FAILED"
        )
    ]
    rover.mission_history = history

    history_file = tmp_path / "export.json"

    rover.export_mission_history(str(history_file))

    exported = json.loads(history_file.read_text())

    assert exported == history


def test_export_mission_history_excludes_invalid_records(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    valid = _valid_mission_record(mission_number=1)
    invalid = _valid_mission_record(
        mission_number=2,
        status="IN_PROGRESS"
    )

    rover.mission_history = [valid, invalid]

    history_file = tmp_path / "export.json"

    rover.export_mission_history(str(history_file))

    exported = json.loads(history_file.read_text())

    assert exported == [valid]
    assert rover.mission_history == [valid, invalid]


def test_export_mission_history_exports_empty_history(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)
    history_file = tmp_path / "empty.json"

    rover.export_mission_history(str(history_file))

    assert json.loads(history_file.read_text()) == []


# ------------------------------------------------------------
# E. calculate_mission_history_statistics()
# ------------------------------------------------------------

def test_mission_history_statistics_handles_empty_history(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    statistics = rover.calculate_mission_history_statistics()

    assert statistics == {
        "total_recorded": 0,
        "successful": 0,
        "failed": 0,
        "completion_rate": 0.0,
        "total_distance": 0.0,
        "average_distance": 0.0,
        "average_clearance": 0.0,
        "recovery_frequency": 0.0,
        "movement_efficiency": 0.0,
        "total_movement_attempts": 0,
        "total_successful_movements": 0,
        "total_failed_movements": 0
    }



def test_mission_history_statistics_calculates_mixed_history_correctly(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)

    rover.mission_history = [
        _valid_mission_record(
            mission_number=1,
            status="SUCCESS",
            normal_movements=3,
            recovery_movements=1,
            successful_movements=4,
            failed_movements=1,
            distance_travelled=10.0,
            minimum_clearance=2.0
        ),
        _valid_mission_record(
            mission_number=2,
            status="FAILED",
            normal_movements=0,
            recovery_movements=2,
            successful_movements=2,
            failed_movements=2,
            distance_travelled=6.0,
            minimum_clearance=1.0
        ),
        _valid_mission_record(
            mission_number=3,
            status="SUCCESS",
            normal_movements=4,
            recovery_movements=0,
            successful_movements=4,
            failed_movements=0,
            distance_travelled=8.0,
            minimum_clearance=3.0
        )
    ]

    statistics = rover.calculate_mission_history_statistics()

    assert statistics == {
        "total_recorded": 3,
        "successful": 2,
        "failed": 1,
        "completion_rate": 66.67,
        "total_distance": 24.0,
        "average_distance": 8.0,
        "average_clearance": 2.0,
        "recovery_frequency": 30.0,
        "movement_efficiency": 76.92,
        "total_movement_attempts": 13,
        "total_successful_movements": 10,
        "total_failed_movements": 3
    }


def test_mission_history_statistics_handles_zero_movement_attempts(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)

    rover.mission_history = [
        _valid_mission_record(
            successful_movements=0,
            failed_movements=0,
            recovery_movements=0
        )
    ]

    statistics = rover.calculate_mission_history_statistics()

    assert statistics["recovery_frequency"] == 0.0
    assert statistics["movement_efficiency"] == 0.0
    assert statistics["total_movement_attempts"] == 0


def test_mission_history_statistics_does_not_mutate_history(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    history = [
        _valid_mission_record(),
        _valid_mission_record(
            mission_number=2,
            status="FAILED"
        )
    ]
    rover.mission_history = [record.copy() for record in history]

    before = [record.copy() for record in rover.mission_history]

    rover.calculate_mission_history_statistics()

    assert rover.mission_history == before



# ============================================================
# PHASE 25 — SECTION 4.1: MOVEMENT COUNTER CONSISTENCY
# ============================================================

@pytest.mark.parametrize(
    "normal,recovery,successful",
    [
        (0, 0, 0),
        (1, 0, 1),
        (0, 1, 1),
        (3, 2, 5),
        (10, 5, 15),
    ]
)
def test_validate_mission_record_accepts_consistent_movement_counters(
    monkeypatch,
    normal,
    recovery,
    successful
):
    rover = _make_history_test_rover(monkeypatch)

    mission = _valid_mission_record(
        normal_movements=normal,
        recovery_movements=recovery,
        successful_movements=successful
    )

    assert rover.validate_mission_record(mission) is True


@pytest.mark.parametrize(
    "normal,recovery,successful",
    [
        (1, 0, 0),
        (0, 1, 0),
        (2, 2, 3),
        (5, 3, 9),
        (0, 0, 1),
    ]
)
def test_validate_mission_record_rejects_inconsistent_movement_counters(
    monkeypatch,
    normal,
    recovery,
    successful
):
    rover = _make_history_test_rover(monkeypatch)

    mission = _valid_mission_record(
        normal_movements=normal,
        recovery_movements=recovery,
        successful_movements=successful
    )

    assert rover.validate_mission_record(mission) is False


def test_validate_mission_record_accepts_failed_movements_separately(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)

    mission = _valid_mission_record(
        normal_movements=2,
        recovery_movements=1,
        successful_movements=3,
        failed_movements=4
    )

    assert rover.validate_mission_record(mission) is True


def test_export_mission_history_excludes_inconsistent_records(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    valid = _valid_mission_record(mission_number=1)

    invalid = _valid_mission_record(
        mission_number=2,
        normal_movements=3,
        recovery_movements=2,
        successful_movements=4
    )

    rover.mission_history = [valid, invalid]

    history_file = tmp_path / "consistency_export.json"

    rover.export_mission_history(str(history_file))

    exported = json.loads(history_file.read_text())

    assert exported == [valid]
    assert rover.mission_history == [valid, invalid]


def test_load_mission_history_skips_inconsistent_records(
    monkeypatch,
    tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    valid = _valid_mission_record(mission_number=1)

    invalid = _valid_mission_record(
        mission_number=2,
        normal_movements=4,
        recovery_movements=1,
        successful_movements=4
    )

    history_file = tmp_path / "consistency_load.json"
    history_file.write_text(json.dumps([valid, invalid]))

    rover.load_mission_history(str(history_file))

    assert rover.mission_history == [valid]
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0


# ============================================================
# PHASE 25 — SECTION 4.2: STATISTICS INPUT ROBUSTNESS
# ============================================================


def test_statistics_skips_record_with_missing_required_field(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)

    valid = _valid_mission_record()
    invalid = _valid_mission_record(mission_number=2)
    del invalid["distance_travelled"]

    rover.mission_history = [valid, invalid]

    statistics = rover.calculate_mission_history_statistics()

    assert statistics["total_recorded"] == 1
    assert statistics["successful"] == 1
    assert statistics["failed"] == 0
    assert statistics["total_distance"] == 5.25


def test_statistics_skips_non_dictionary_record(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    valid = _valid_mission_record()

    rover.mission_history = [valid, None]

    statistics = rover.calculate_mission_history_statistics()

    assert statistics["total_recorded"] == 1
    assert statistics["successful"] == 1


def test_statistics_skips_record_with_invalid_status(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    valid = _valid_mission_record()

    invalid = _valid_mission_record(
        mission_number=2,
        status="RUNNING"
    )

    rover.mission_history = [valid, invalid]

    statistics = rover.calculate_mission_history_statistics()

    assert statistics["total_recorded"] == 1
    assert statistics["successful"] == 1
    assert statistics["failed"] == 0



def test_export_mission_history_returns_true_on_success(monkeypatch, tmp_path):
    rover = _make_history_test_rover(monkeypatch)
    rover.mission_history = [_valid_mission_record()]

    filename = tmp_path / "mission_history.json"

    result = rover.export_mission_history(str(filename))

    assert result is True
    assert filename.exists()

    with open(filename, "r") as file:
        exported = json.load(file)

    assert exported == rover.mission_history


def test_export_mission_history_returns_false_on_permission_error(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)
    filename = tmp_path / "mission_history.json"

    def raise_permission_error(*args, **kwargs):
        raise PermissionError("Permission denied")

    monkeypatch.setattr("builtins.open", raise_permission_error)

    result = rover.export_mission_history(str(filename))

    assert result is False


def test_export_mission_history_returns_false_when_directory_is_missing(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    filename = tmp_path / "missing_directory" / "history.json"

    result = rover.export_mission_history(str(filename))

    assert result is False
    assert not filename.exists()


def test_record_mission_preserves_record_when_export_fails(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.total_missions = 1
    rover.mission_status = "SUCCESS"
    rover.navigation_steps = 3
    rover.normal_movements = 2
    rover.recovery_movements = 0
    rover.successful_movements = 2
    rover.failed_movements = 0
    rover.total_distance_travelled = 5.0
    rover.minimum_obstacle_clearance = 1.5

    monkeypatch.setattr(
        rover,
        "export_mission_history",
        lambda: False
    )

    rover.record_mission()

    assert len(rover.mission_history) == 1
    assert rover.mission_history[0]["mission_number"] == 1
    assert rover.mission_history[0]["status"] == "SUCCESS"
    assert rover.mission_history[0]["distance_travelled"] == 5.0


def test_load_mission_history_preserves_memory_on_permission_error(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    existing_record = _valid_mission_record()
    rover.mission_history = [existing_record]
    rover.total_missions = 1
    rover.completed_missions = 1
    rover.failed_missions = 0

    filename = tmp_path / "mission_history.json"
    filename.write_text("[]")

    def raise_permission_error(*args, **kwargs):
        raise PermissionError("Permission denied")

    monkeypatch.setattr("builtins.open", raise_permission_error)

    rover.load_mission_history(str(filename))

    assert rover.mission_history == [existing_record]
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0



# ==========================================
# SECTION 4.4 — FILE-SYSTEM FAILURE HANDLING
# ==========================================

def test_export_mission_history_writes_valid_records(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)
    rover.mission_history = [
        _valid_mission_record(mission_number=1),
        _valid_mission_record(
            mission_number=2,
            status="FAILED"
        )
    ]

    output_file = tmp_path / "mission_history.json"

    result = rover.export_mission_history(str(output_file))

    assert result is True

    with open(output_file, "r") as file:
        exported = json.load(file)

    assert exported == rover.mission_history


def test_export_mission_history_excludes_invalid_records(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    valid = _valid_mission_record()
    invalid = _valid_mission_record(mission_number=2)
    invalid["successful_movements"] = 99

    rover.mission_history = [valid, invalid]

    output_file = tmp_path / "mission_history.json"

    result = rover.export_mission_history(str(output_file))

    assert result is True

    with open(output_file, "r") as file:
        exported = json.load(file)

    assert exported == [valid]
    assert rover.mission_history == [valid, invalid]


def test_export_mission_history_returns_false_on_permission_error(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    def fail_open(*args, **kwargs):
        raise PermissionError("Permission denied")

    monkeypatch.setattr("builtins.open", fail_open)

    result = rover.export_mission_history(
        str(tmp_path / "mission_history.json")
    )

    assert result is False


def test_export_mission_history_returns_false_on_missing_directory(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    output_file = tmp_path / "missing" / "mission_history.json"

    result = rover.export_mission_history(str(output_file))

    assert result is False


def test_export_failure_preserves_in_memory_history(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    original_history = [
        _valid_mission_record(),
        _valid_mission_record(mission_number=2)
    ]

    rover.mission_history = original_history.copy()

    def fail_open(*args, **kwargs):
        raise OSError("Disk unavailable")

    monkeypatch.setattr("builtins.open", fail_open)

    result = rover.export_mission_history(
        str(tmp_path / "mission_history.json")
    )

    assert result is False
    assert rover.mission_history == original_history


def test_record_mission_preserves_record_when_export_fails(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "export_mission_history",
        lambda: False
    )

    previous_count = len(rover.mission_history)

    rover.total_missions = 1
    rover.mission_status = "FAILED"

    rover.record_mission()

    assert len(rover.mission_history) == previous_count + 1

    recorded = rover.mission_history[-1]

    assert recorded["mission_number"] == 1
    assert recorded["status"] == "FAILED"

    assert rover.validate_mission_record(recorded)


def test_record_mission_continues_after_export_failure(
    monkeypatch, capsys
):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "export_mission_history",
        lambda: False
    )

    rover.total_missions = 1
    rover.mission_status = "FAILED"

    rover.record_mission()

    output = capsys.readouterr().out

    assert "WARNING: Mission record saved in memory only." in output


def test_record_mission_reports_successful_export(
    monkeypatch, capsys
):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "export_mission_history",
        lambda: True
    )

    rover.total_missions = 1
    rover.mission_status = "SUCCESS"

    rover.record_mission()

    output = capsys.readouterr().out

    assert "Mission record saved successfully." in output


# ==========================================
# SECTION 4.5 — ATOMIC PERSISTENCE
# ==========================================

def test_atomic_export_replaces_existing_history(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    original = _valid_mission_record(mission_number=1)
    updated = [
        original,
        _valid_mission_record(
            mission_number=2,
            status="FAILED"
        )
    ]

    rover.mission_history = updated

    output_file = tmp_path / "mission_history.json"
    output_file.write_text(json.dumps([original]))

    result = rover.export_mission_history(str(output_file))

    assert result is True

    with open(output_file, "r") as file:
        exported = json.load(file)

    assert exported == updated
    assert not (tmp_path / "mission_history.json.tmp").exists()


def test_atomic_export_preserves_original_when_replace_fails(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    original = [_valid_mission_record()]
    updated = original + [
        _valid_mission_record(mission_number=2)
    ]

    rover.mission_history = updated

    output_file = tmp_path / "mission_history.json"
    output_file.write_text(json.dumps(original))

    def fail_replace(source, destination):
        raise OSError("Replacement failed")

    monkeypatch.setattr("os.replace", fail_replace)

    result = rover.export_mission_history(str(output_file))

    assert result is False

    with open(output_file, "r") as file:
        preserved = json.load(file)

    assert preserved == original
    assert rover.mission_history == updated
    assert not (tmp_path / "mission_history.json.tmp").exists()


def test_atomic_export_preserves_original_when_temporary_write_fails(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    original = [_valid_mission_record()]
    rover.mission_history = original.copy()

    output_file = tmp_path / "mission_history.json"
    output_file.write_text(json.dumps(original))

    real_open = open

    def fail_temporary_write(filename, mode="r", *args, **kwargs):
        if str(filename).endswith(".tmp") and "w" in mode:
            raise OSError("Temporary write failed")

        return real_open(filename, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fail_temporary_write)

    result = rover.export_mission_history(str(output_file))

    assert result is False

    with real_open(output_file, "r") as file:
        preserved = json.load(file)

    assert preserved == original
    assert not (tmp_path / "mission_history.json.tmp").exists()


def test_atomic_export_cleans_temporary_file_after_replace_failure(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)
    rover.mission_history = [_valid_mission_record()]

    output_file = tmp_path / "mission_history.json"

    monkeypatch.setattr(
        "os.replace",
        lambda *args: (_ for _ in ()).throw(
            OSError("Replacement failed")
        )
    )

    result = rover.export_mission_history(str(output_file))

    assert result is False
    assert not (tmp_path / "mission_history.json.tmp").exists()


def test_export_recovers_after_storage_becomes_available(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    rover.mission_history = [
        _valid_mission_record(),
        _valid_mission_record(mission_number=2)
    ]

    output_file = tmp_path / "mission_history.json"

    def fail_replace(source, destination):
        raise OSError("Storage temporarily unavailable")

    monkeypatch.setattr("os.replace", fail_replace)

    first_result = rover.export_mission_history(str(output_file))

    assert first_result is False

    monkeypatch.undo()

    second_result = rover.export_mission_history(str(output_file))

    assert second_result is True

    with open(output_file, "r") as file:
        exported = json.load(file)

    assert exported == rover.mission_history


def test_atomic_export_can_be_reloaded_with_correct_counters(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    rover.mission_history = [
        _valid_mission_record(
            mission_number=1,
            status="SUCCESS"
        ),
        _valid_mission_record(
            mission_number=2,
            status="FAILED"
        ),
        _valid_mission_record(
            mission_number=3,
            status="SUCCESS"
        )
    ]

    output_file = tmp_path / "mission_history.json"

    assert rover.export_mission_history(str(output_file)) is True

    reloaded_rover = _make_history_test_rover(monkeypatch)

    reloaded_rover.load_mission_history(str(output_file))

    assert reloaded_rover.mission_history == rover.mission_history
    assert reloaded_rover.total_missions == 3
    assert reloaded_rover.completed_missions == 2
    assert reloaded_rover.failed_missions == 1


# ==========================================
# SECTION 4.6 — STALE TEMPORARY FILES
# ==========================================

def test_export_overwrites_stale_temporary_file(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    rover.mission_history = [_valid_mission_record()]

    output_file = tmp_path / "mission_history.json"
    temporary_file = tmp_path / "mission_history.json.tmp"

    temporary_file.write_text("INVALID OLD DATA")

    result = rover.export_mission_history(str(output_file))

    assert result is True
    assert not temporary_file.exists()

    with open(output_file, "r") as file:
        exported = json.load(file)

    assert exported == rover.mission_history


def test_failed_export_preserves_original_with_stale_temp_file(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    original = [_valid_mission_record()]
    rover.mission_history = original

    output_file = tmp_path / "mission_history.json"
    temporary_file = tmp_path / "mission_history.json.tmp"

    output_file.write_text(json.dumps(original))
    temporary_file.write_text("STALE DATA")

    monkeypatch.setattr(
        "os.replace",
        lambda *args: (_ for _ in ()).throw(
            OSError("Replacement failed")
        )
    )

    result = rover.export_mission_history(str(output_file))

    assert result is False

    with open(output_file, "r") as file:
        preserved = json.load(file)

    assert preserved == original
    assert not temporary_file.exists()


def test_loader_ignores_stale_temporary_file(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    valid_history = [
        _valid_mission_record()
    ]

    output_file = tmp_path / "mission_history.json"
    temporary_file = tmp_path / "mission_history.json.tmp"

    output_file.write_text(json.dumps(valid_history))
    temporary_file.write_text("INVALID TEMPORARY DATA")

    rover.load_mission_history(str(output_file))

    assert rover.mission_history == valid_history
    assert rover.total_missions == 1
    assert rover.completed_missions == 1
    assert rover.failed_missions == 0


def test_loader_does_not_load_history_from_temp_file(
    monkeypatch, tmp_path
):
    rover = _make_history_test_rover(monkeypatch)

    temporary_file = tmp_path / "mission_history.json.tmp"

    temporary_file.write_text(
        json.dumps([_valid_mission_record()])
    )

    output_file = tmp_path / "mission_history.json"

    rover.mission_history = []

    rover.load_mission_history(str(output_file))

    assert rover.mission_history == []
    assert rover.total_missions == 0
    assert rover.completed_missions == 0
    assert rover.failed_missions == 0


# ==========================================
# SECTION 5.1 — LIDAR MEASUREMENT AND SCANNING
# ==========================================

def test_lidar_measure_detects_obstacle_directly_ahead(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.obstacles = [(5.0, 0.0, 0.5)]

    assert rover.lidar_measure(0) == pytest.approx(4.5)


def test_lidar_measure_detects_obstacle_at_ninety_degrees(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.obstacles = [(0.0, 5.0, 0.5)]

    assert rover.lidar_measure(90) == pytest.approx(4.5)


def test_lidar_measure_ignores_obstacle_behind_rover(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.obstacles = [(-5.0, 0.0, 1.0)]

    assert rover.lidar_measure(0) == rover.lidar_range


def test_lidar_measure_returns_maximum_range_when_no_obstacles(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = []

    assert rover.lidar_measure(0) == rover.lidar_range


def test_lidar_measure_ignores_obstacle_outside_laser_path(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.obstacles = [(5.0, 2.0, 0.5)]

    assert rover.lidar_measure(0) == rover.lidar_range


def test_lidar_measure_detects_tangent_obstacle(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.obstacles = [(5.0, 1.0, 1.0)]

    assert rover.lidar_measure(0) == pytest.approx(5.0)


def test_lidar_measure_returns_nearest_obstacle(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.obstacles = [
        (5.0, 0.0, 1.0),
        (3.0, 0.0, 0.5)
    ]

    assert rover.lidar_measure(0) == pytest.approx(2.5)


def test_lidar_measure_respects_lidar_maximum_range(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.lidar_range = 10.0
    rover.obstacles = [(12.0, 0.0, 1.0)]

    assert rover.lidar_measure(0) == 10.0


def test_lidar_measure_uses_rover_heading(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.theta = 90.0
    rover.obstacles = [(0.0, 5.0, 0.5)]

    assert rover.lidar_measure(0) == pytest.approx(4.5)


def test_lidar_measure_combines_heading_and_relative_angle(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.theta = 90.0
    rover.obstacles = [(-5.0, 0.0, 0.5)]

    assert rover.lidar_measure(90) == pytest.approx(4.5)


def test_lidar_measure_supports_negative_relative_angle(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.obstacles = [(0.0, -5.0, 0.5)]

    assert rover.lidar_measure(-90) == pytest.approx(4.5)


def test_lidar_measure_detects_zero_distance_intersection(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.obstacles = [(0.5, 0.0, 0.5)]

    assert rover.lidar_measure(0) == pytest.approx(0.0)


def test_lidar_measure_uses_custom_lidar_range(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.lidar_range = 3.0
    rover.obstacles = [(5.0, 0.0, 0.5)]

    assert rover.lidar_measure(0) == 3.0


def test_lidar_scan_returns_expected_number_of_measurements(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    scan = rover.lidar_scan(resolution=10)

    assert len(scan) == 36


def test_lidar_scan_uses_expected_angles(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    scan = rover.lidar_scan(resolution=90)

    assert list(scan.keys()) == [0, 90, 180, 270]


def test_lidar_scan_uses_custom_resolution(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    scan = rover.lidar_scan(resolution=45)

    assert len(scan) == 8
    assert list(scan.keys()) == list(range(0, 360, 45))


def test_lidar_scan_stores_measurement_for_every_angle(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    scan = rover.lidar_scan(resolution=60)

    assert len(scan) == 6

    for angle, distance in scan.items():
        assert distance == rover.lidar_measure(angle)


def test_lidar_scan_calls_measurement_once_per_angle(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    measured_angles = []

    def fake_lidar_measure(angle):
        measured_angles.append(angle)
        return 5.0

    monkeypatch.setattr(rover, "lidar_measure", fake_lidar_measure)

    scan = rover.lidar_scan(resolution=90)

    assert measured_angles == [0, 90, 180, 270]
    assert len(scan) == 4
    assert all(distance == 5.0 for distance in scan.values())


def test_lidar_scan_returns_empty_dictionary_when_resolution_exceeds_360(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)

    scan = rover.lidar_scan(resolution=361)

    assert scan == {0: rover.lidar_measure(0)}



# ==========================================
# SECTION 5.2 — LIDAR POINT CLOUD
# ==========================================

def test_point_cloud_converts_zero_degree_measurement(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 2.0
    rover.y = 3.0

    points = rover.lidar_point_cloud({0: 5.0})

    assert len(points) == 1
    assert points[0][0] == pytest.approx(7.0)
    assert points[0][1] == pytest.approx(3.0)


def test_point_cloud_converts_ninety_degree_measurement(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 2.0
    rover.y = 3.0

    points = rover.lidar_point_cloud({90: 5.0})

    assert len(points) == 1
    assert points[0][0] == pytest.approx(2.0)
    assert points[0][1] == pytest.approx(8.0)


def test_point_cloud_converts_one_hundred_eighty_degree_measurement(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 2.0
    rover.y = 3.0

    points = rover.lidar_point_cloud({180: 5.0})

    assert len(points) == 1
    assert points[0][0] == pytest.approx(-3.0)
    assert points[0][1] == pytest.approx(3.0)


def test_point_cloud_converts_two_hundred_seventy_degree_measurement(
    monkeypatch
):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 2.0
    rover.y = 3.0

    points = rover.lidar_point_cloud({270: 5.0})

    assert len(points) == 1
    assert points[0][0] == pytest.approx(2.0)
    assert points[0][1] == pytest.approx(-2.0)


def test_point_cloud_uses_rover_heading(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.theta = 90.0

    points = rover.lidar_point_cloud({0: 5.0})

    assert len(points) == 1
    assert points[0][0] == pytest.approx(0.0)
    assert points[0][1] == pytest.approx(5.0)


def test_point_cloud_combines_heading_and_relative_angle(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0
    rover.theta = 90.0

    points = rover.lidar_point_cloud({90: 5.0})

    assert len(points) == 1
    assert points[0][0] == pytest.approx(-5.0)
    assert points[0][1] == pytest.approx(0.0)


def test_point_cloud_ignores_no_hit_measurements(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    points = rover.lidar_point_cloud({
        0: 10.0,
        90: 10.0,
        180: 10.0
    })

    assert points == []


def test_point_cloud_ignores_measurements_beyond_sensor_range(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    points = rover.lidar_point_cloud({
        0: 12.0
    })

    assert points == []


def test_point_cloud_processes_multiple_measurements(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0

    points = rover.lidar_point_cloud({
        0: 2.0,
        90: 3.0,
        180: 4.0
    })

    expected = [
        (2.0, 0.0),
        (0.0, 3.0),
        (-4.0, 0.0)
    ]

    assert len(points) == len(expected)

    for actual_point, expected_point in zip(points, expected):
        assert actual_point[0] == pytest.approx(expected_point[0])
        assert actual_point[1] == pytest.approx(expected_point[1])

def test_point_cloud_preserves_rover_position(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 4.0
    rover.y = 6.0

    original_position = (rover.x, rover.y)

    rover.lidar_point_cloud({0: 3.0, 90: 4.0})

    assert (rover.x, rover.y) == original_position


def test_point_cloud_preserves_rover_heading(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.theta = 135.0

    original_heading = rover.theta

    rover.lidar_point_cloud({0: 3.0})

    assert rover.theta == original_heading


def test_point_cloud_returns_list_of_coordinate_tuples(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    points = rover.lidar_point_cloud({0: 2.0, 90: 3.0})

    assert isinstance(points, list)

    for point in points:
        assert isinstance(point, tuple)
        assert len(point) == 2
        assert all(isinstance(value, float) for value in point)


def test_point_cloud_returns_empty_list_for_empty_scan(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    assert rover.lidar_point_cloud({}) == []



# ============================================================
# SECTION 5.3 — RECOVERY SELECTION AND EXECUTION
# ============================================================

def test_recovery_selects_smallest_angle_without_goal(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    candidates = [
        {"angle": 45, "end_x": 1, "end_y": 1, "safe": True},
        {"angle": -15, "end_x": 2, "end_y": 1, "safe": True},
        {"angle": 30, "end_x": 3, "end_y": 1, "safe": True},
    ]

    selected = rover.select_recovery_candidate(candidates)

    assert selected == candidates[1]


def test_recovery_ignores_unsafe_candidates(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    candidates = [
        {"angle": 5, "end_x": 1, "end_y": 1, "safe": False},
        {"angle": 30, "end_x": 2, "end_y": 1, "safe": True},
    ]

    selected = rover.select_recovery_candidate(candidates)

    assert selected == candidates[1]


def test_recovery_returns_none_when_no_safe_candidates(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    candidates = [
        {"angle": 0, "end_x": 1, "end_y": 0, "safe": False},
        {"angle": 30, "end_x": 1, "end_y": 1, "safe": False},
    ]

    assert rover.select_recovery_candidate(candidates) is None


def test_recovery_returns_none_for_empty_candidates(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    assert rover.select_recovery_candidate([]) is None


def test_goal_directed_recovery_selects_greatest_progress(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0

    candidates = [
        {"angle": 0, "end_x": 1.0, "end_y": 0.0, "safe": True},
        {"angle": 30, "end_x": 2.0, "end_y": 0.0, "safe": True},
        {"angle": 60, "end_x": 3.0, "end_y": 0.0, "safe": True},
    ]

    selected = rover.select_recovery_candidate(
        candidates,
        goal_x=5.0,
        goal_y=0.0
    )

    assert selected == candidates[2]
    assert selected["recovery_progress"] == pytest.approx(3.0)


def test_goal_directed_recovery_rejects_insufficient_progress(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0

    candidates = [
        {"angle": 0, "end_x": 0.01, "end_y": 0.0, "safe": True},
        {"angle": 30, "end_x": 0.02, "end_y": 0.0, "safe": True},
    ]

    selected = rover.select_recovery_candidate(
        candidates,
        goal_x=5.0,
        goal_y=0.0
    )

    assert selected is None


def test_goal_directed_recovery_accepts_exact_minimum_progress(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0

    candidates = [
        {"angle": 0, "end_x": 0.05, "end_y": 0.0, "safe": True},
    ]

    selected = rover.select_recovery_candidate(
        candidates,
        goal_x=5.0,
        goal_y=0.0
    )

    assert selected is candidates[0]
    assert selected["recovery_progress"] == pytest.approx(0.05)


def test_goal_directed_recovery_ignores_unsafe_progress(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 0.0
    rover.y = 0.0

    candidates = [
        {"angle": 0, "end_x": 4.0, "end_y": 0.0, "safe": False},
        {"angle": 30, "end_x": 1.0, "end_y": 0.0, "safe": True},
    ]

    selected = rover.select_recovery_candidate(
        candidates,
        goal_x=5.0,
        goal_y=0.0
    )

    assert selected is candidates[1]


def test_recovery_without_goal_uses_legacy_selection_if_one_goal_coordinate_missing(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    candidates = [
        {"angle": 40, "end_x": 1, "end_y": 1, "safe": True},
        {"angle": -10, "end_x": 2, "end_y": 1, "safe": True},
    ]

    selected = rover.select_recovery_candidate(
        candidates,
        goal_x=5.0,
        goal_y=None
    )

    assert selected is candidates[1]


def test_attempt_recovery_stops_when_emergency_stop_active(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.emergency_stop = True

    def unexpected_generation(distance):
        raise AssertionError("Candidates must not be generated.")

    monkeypatch.setattr(
        rover,
        "generate_recovery_candidates",
        unexpected_generation
    )

    assert rover.attempt_recovery() is False


def test_attempt_recovery_fails_when_no_candidate_selected(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "generate_recovery_candidates",
        lambda distance: []
    )

    assert rover.attempt_recovery() is False


def test_attempt_recovery_executes_selected_candidate(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    candidate = {
        "angle": 30,
        "end_x": 2.0,
        "end_y": 1.0,
        "safe": True
    }

    monkeypatch.setattr(
        rover,
        "generate_recovery_candidates",
        lambda distance: [candidate]
    )

    executed = []

    def fake_execute(selected):
        executed.append(selected)
        return True

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        fake_execute
    )

    assert rover.attempt_recovery(distance=2.0) is True
    assert executed == [candidate]


def test_attempt_recovery_returns_false_when_execution_fails(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    candidate = {
        "angle": 30,
        "end_x": 2.0,
        "end_y": 1.0,
        "safe": True
    }

    monkeypatch.setattr(
        rover,
        "generate_recovery_candidates",
        lambda distance: [candidate]
    )

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        lambda selected: False
    )

    assert rover.attempt_recovery() is False


def test_attempt_recovery_passes_goal_coordinates_to_selection(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    candidate = {
        "angle": 30,
        "end_x": 2.0,
        "end_y": 1.0,
        "safe": True
    }

    monkeypatch.setattr(
        rover,
        "generate_recovery_candidates",
        lambda distance: [candidate]
    )

    selection_calls = []

    def fake_select(candidates, goal_x=None, goal_y=None):
        selection_calls.append((candidates, goal_x, goal_y))
        return candidate

    monkeypatch.setattr(
        rover,
        "select_recovery_candidate",
        fake_select
    )

    monkeypatch.setattr(
        rover,
        "execute_candidate_path",
        lambda selected: True
    )

    assert rover.attempt_recovery(
        distance=1.5,
        goal_x=8.0,
        goal_y=6.0
    ) is True

    assert selection_calls == [( [candidate], 8.0, 6.0 )]



# ============================================================
# SECTION 5.4 — OCCUPANCY MAPPING AND FREE-SPACE MARKING
# ============================================================

def test_mark_obstacles_marks_correct_grid_cell(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.mark_obstacles([(2.0, 3.0)])

    grid_x, grid_y = rover.world_to_grid(2.0, 3.0)

    assert rover.occupancy_grid[grid_y, grid_x] == 1


def test_mark_obstacles_marks_multiple_cells(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    points = [
        (2.0, 3.0),
        (4.0, 5.0),
        (6.0, 7.0)
    ]

    rover.mark_obstacles(points)

    for x, y in points:
        grid_x, grid_y = rover.world_to_grid(x, y)
        assert rover.occupancy_grid[grid_y, grid_x] == 1


def test_mark_obstacles_ignores_out_of_bounds_points(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.mark_obstacles([
        (-1.0, 2.0),
        (2.0, -1.0),
        (25.0, 2.0),
        (2.0, 25.0)
    ])

    assert np.count_nonzero(rover.occupancy_grid == 1) == 0


def test_mark_obstacles_updates_log_odds(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.mark_obstacles([(2.0, 3.0)])

    grid_x, grid_y = rover.world_to_grid(2.0, 3.0)

    assert rover.log_odds_grid[grid_y, grid_x] > 0


def test_mark_obstacles_preserves_unrelated_cells(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.mark_obstacles([(2.0, 3.0)])

    unrelated_x, unrelated_y = rover.world_to_grid(8.0, 8.0)

    assert rover.occupancy_grid[unrelated_y, unrelated_x] == -1


def test_mark_obstacles_handles_empty_points(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.mark_obstacles([])

    assert np.count_nonzero(rover.occupancy_grid == 1) == 0


def test_mark_free_space_marks_cells_along_horizontal_ray(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 2.0
    rover.y = 2.0
    rover.theta = 0.0

    rover.mark_free_space({0: 3.0})

    start_x, start_y = rover.world_to_grid(2.0, 2.0)
    end_x, end_y = rover.world_to_grid(5.0, 2.0)

    for grid_x in range(start_x, end_x):
        assert rover.occupancy_grid[start_y, grid_x] == 0


def test_mark_free_space_marks_cells_along_vertical_ray(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 2.0
    rover.y = 2.0
    rover.theta = 0.0

    rover.mark_free_space({90: 3.0})

    start_x, start_y = rover.world_to_grid(2.0, 2.0)
    end_x, end_y = rover.world_to_grid(2.0, 5.0)

    for grid_y in range(start_y, end_y):
        assert rover.occupancy_grid[grid_y, start_x] == 0


def test_mark_free_space_excludes_lidar_endpoint(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 2.0
    rover.y = 2.0

    rover.mark_free_space({0: 3.0})

    end_x, end_y = rover.world_to_grid(5.0, 2.0)

    assert rover.occupancy_grid[end_y, end_x] == -1


def test_mark_free_space_does_not_overwrite_occupied_cells(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 2.0
    rover.y = 2.0

    occupied_x, occupied_y = rover.world_to_grid(3.0, 2.0)
    rover.occupancy_grid[occupied_y, occupied_x] = 1

    rover.mark_free_space({0: 3.0})

    assert rover.occupancy_grid[occupied_y, occupied_x] == 1


def test_mark_free_space_updates_log_odds(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 2.0
    rover.y = 2.0

    rover.mark_free_space({0: 3.0})

    grid_x, grid_y = rover.world_to_grid(2.5, 2.0)

    assert rover.log_odds_grid[grid_y, grid_x] < 0


def test_mark_free_space_uses_rover_heading(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 2.0
    rover.y = 2.0
    rover.theta = 90.0

    rover.mark_free_space({0: 2.0})

    vertical_x, vertical_y = rover.world_to_grid(2.0, 3.0)
    horizontal_x, horizontal_y = rover.world_to_grid(3.0, 2.0)

    assert rover.occupancy_grid[vertical_y, vertical_x] == 0
    assert rover.occupancy_grid[horizontal_y, horizontal_x] == -1


def test_mark_free_space_handles_empty_scan(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.mark_free_space({})

    assert np.count_nonzero(rover.occupancy_grid == 0) == 0


def test_mark_free_space_ignores_out_of_bounds_cells(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 19.0
    rover.y = 19.0

    rover.mark_free_space({0: 5.0})

    assert np.count_nonzero(rover.occupancy_grid == 0) > 0
    assert rover.occupancy_grid.shape == (rover.grid_height, rover.grid_width)


def test_mark_free_space_preserves_unrelated_unknown_cells(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 2.0
    rover.y = 2.0

    rover.mark_free_space({0: 3.0})

    unrelated_x, unrelated_y = rover.world_to_grid(10.0, 10.0)

    assert rover.occupancy_grid[unrelated_y, unrelated_x] == -1


def test_mark_free_space_preserves_occupied_cell_log_odds(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.create_occupancy_grid()

    rover.x = 2.0
    rover.y = 2.0

    occupied_x, occupied_y = rover.world_to_grid(3.0, 2.0)
    rover.occupancy_grid[occupied_y, occupied_x] = 1
    rover.log_odds_grid[occupied_y, occupied_x] = 2.0

    rover.mark_free_space({0: 3.0})

    assert rover.log_odds_grid[occupied_y, occupied_x] == pytest.approx(2.0)


# ============================================================
# SECTION 5.5 — COLLISION PREDICTION AND SAFE MOVEMENT
# ============================================================

def test_check_predicted_collision_uses_predicted_position(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.x = 2.0
    rover.y = 2.0
    rover.theta = 0.0

    predicted = []

    def fake_predict(distance):
        predicted.append(distance)
        return 5.0, 2.0

    monkeypatch.setattr(rover, "predict_position", fake_predict)

    rover.obstacles = [(5.0, 2.0, 0.5)]

    rover.check_predicted_collision(3.0)

    assert predicted == [3.0]


def test_check_predicted_collision_reports_collision(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "predict_position",
        lambda distance: (5.0, 5.0)
    )

    rover.obstacles = [(5.0, 5.0, 0.5)]

    rover.check_predicted_collision(1.0)

    assert "COLLISION!" in capsys.readouterr().out


def test_check_predicted_collision_reports_warning(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "predict_position",
        lambda distance: (5.0, 5.0)
    )

    rover.obstacles = [(6.0, 5.0, 0.1)]

    rover.check_predicted_collision(1.0)

    assert "WARNING!" in capsys.readouterr().out


def test_check_predicted_collision_reports_safe(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "predict_position",
        lambda distance: (5.0, 5.0)
    )

    rover.obstacles = [(10.0, 10.0, 0.5)]

    rover.check_predicted_collision(1.0)

    assert "SAFE" in capsys.readouterr().out


def test_check_predicted_collision_handles_multiple_obstacles(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "predict_position",
        lambda distance: (5.0, 5.0)
    )

    rover.obstacles = [
        (5.0, 5.0, 0.5),
        (10.0, 10.0, 0.5)
    ]

    rover.check_predicted_collision(1.0)

    output = capsys.readouterr().out

    assert "Obstacle 1:" in output
    assert "Obstacle 2:" in output


def test_check_predicted_collision_handles_no_obstacles(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover,
        "predict_position",
        lambda distance: (5.0, 5.0)
    )

    rover.obstacles = []

    rover.check_predicted_collision(1.0)

    assert "PREDICTED COLLISION CHECK" in capsys.readouterr().out


def test_check_path_collision_samples_expected_number_of_positions(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.x = 2.0
    rover.y = 2.0
    rover.theta = 0.0
    rover.obstacles = []

    rover.check_path_collision(3.0)

    assert len(rover.last_checked_path) == 31


def test_check_path_collision_returns_infinite_clearance_without_obstacles(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.obstacles = []

    clearance = rover.check_path_collision(2.0)

    assert clearance == float("inf")


def test_check_path_collision_returns_minimum_clearance(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.x = 0.0
    rover.y = 0.0
    rover.theta = 0.0
    rover.radius = 0.4
    rover.obstacles = [(1.0, 0.0, 0.1)]

    clearance = rover.check_path_collision(2.0)

    assert clearance == pytest.approx(-0.5)


def test_check_path_collision_updates_minimum_obstacle_clearance(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.obstacles = [(1.0, 0.0, 0.1)]

    rover.minimum_obstacle_clearance = float("inf")

    clearance = rover.check_path_collision(2.0)

    assert rover.minimum_obstacle_clearance == pytest.approx(clearance)


def test_evaluate_directions_restores_original_heading(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.theta = 123.0
    rover.obstacles = []

    monkeypatch.setattr(rover, "check_path_collision", lambda distance: 2.0)
    monkeypatch.setattr(rover, "move_forward", lambda distance: None)
    monkeypatch.setattr(rover, "display_status", lambda: None)
    monkeypatch.setattr(rover, "detect_obstacles", lambda: None)

    rover.evaluate_directions(1.0)

    assert rover.theta == 123.0


def test_evaluate_directions_stores_candidate_paths(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.candidate_paths = {}

    def fake_collision(distance):
        rover.last_checked_path = [(1.0, 2.0), (3.0, 4.0)]
        return 2.0

    monkeypatch.setattr(rover, "check_path_collision", fake_collision)
    monkeypatch.setattr(rover, "move_forward", lambda distance: None)
    monkeypatch.setattr(rover, "display_status", lambda: None)
    monkeypatch.setattr(rover, "detect_obstacles", lambda: None)

    rover.evaluate_directions(1.0)

    assert len(rover.candidate_paths) == 7

    for angle in [0, 30, -30, 60, -60, 90, -90]:
        assert rover.candidate_paths[angle] == [
            (1.0, 2.0),
            (3.0, 4.0)
        ]


def test_evaluate_directions_selects_safest_direction(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.obstacles = []

    clearances = {
        0: 0.8,
        30: 1.2,
        -30: 2.5,
        60: 1.0,
        -60: 0.7,
        90: 1.5,
        -90: 1.1
    }

    monkeypatch.setattr(
        rover,
        "check_path_collision",
        lambda distance: clearances[round(rover.theta - rover.theta % 360)]
        if False else clearances[next(
            angle for angle, value in clearances.items()
            if value == clearances[angle]
        )]
    )

    # Replace collision checking with a deterministic sequence.
    results = iter(clearances.values())

    monkeypatch.setattr(
        rover,
        "check_path_collision",
        lambda distance: next(results)
    )

    monkeypatch.setattr(rover, "move_forward", lambda distance: None)
    monkeypatch.setattr(rover, "display_status", lambda: None)
    monkeypatch.setattr(rover, "detect_obstacles", lambda: None)

    rover.evaluate_directions(1.0)

    assert rover.selected_direction == -30


def test_evaluate_directions_activates_emergency_stop_without_safe_path(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    rover.emergency_stop = False

    monkeypatch.setattr(
        rover,
        "check_path_collision",
        lambda distance: 0.2
    )

    rover.evaluate_directions(1.0)

    assert rover.emergency_stop is True


def test_safe_move_delegates_to_move_forward(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)

    calls = []

    monkeypatch.setattr(
        rover,
        "move_forward",
        lambda distance: calls.append(distance)
    )

    rover.safe_move(2.5)

    assert calls == [2.5]


# ============================================================
# SECTION 5.6 — OBSTACLE AND ENVIRONMENT MANAGEMENT
# ============================================================

def test_add_obstacle_appends_obstacle(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = []

    rover.add_obstacle(3.0, 4.0, 0.5)

    assert rover.obstacles == [(3.0, 4.0, 0.5)]


def test_add_obstacle_preserves_existing_obstacles(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = [(1.0, 2.0, 0.3)]

    rover.add_obstacle(4.0, 5.0, 0.6)

    assert rover.obstacles == [
        (1.0, 2.0, 0.3),
        (4.0, 5.0, 0.6)
    ]


def test_remove_obstacle_removes_correct_index(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = [
        (1.0, 1.0, 0.5),
        (2.0, 2.0, 0.5),
        (3.0, 3.0, 0.5)
    ]

    rover.remove_obstacle(1)

    assert rover.obstacles == [
        (1.0, 1.0, 0.5),
        (3.0, 3.0, 0.5)
    ]


def test_remove_obstacle_ignores_negative_index(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = [(1.0, 1.0, 0.5)]

    rover.remove_obstacle(-1)

    assert rover.obstacles == [(1.0, 1.0, 0.5)]
    assert "Invalid obstacle index" in capsys.readouterr().out


def test_remove_obstacle_ignores_out_of_range_index(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = [(1.0, 1.0, 0.5)]

    rover.remove_obstacle(1)

    assert len(rover.obstacles) == 1
    assert "Invalid obstacle index" in capsys.readouterr().out


def test_move_obstacle_changes_position_and_preserves_radius(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = [
        (1.0, 2.0, 0.5),
        (4.0, 5.0, 0.8)
    ]

    rover.move_obstacle(0, 7.0, 8.0)

    assert rover.obstacles[0] == (7.0, 8.0, 0.5)
    assert rover.obstacles[1] == (4.0, 5.0, 0.8)


def test_move_obstacle_ignores_invalid_index(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = [(1.0, 2.0, 0.5)]

    rover.move_obstacle(5, 7.0, 8.0)

    assert rover.obstacles == [(1.0, 2.0, 0.5)]
    assert "Invalid obstacle index" in capsys.readouterr().out


def test_move_obstacle_ignores_negative_index(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = [(1.0, 2.0, 0.5)]

    rover.move_obstacle(-1, 7.0, 8.0)

    assert rover.obstacles == [(1.0, 2.0, 0.5)]
    assert "Invalid obstacle index" in capsys.readouterr().out


def test_detect_obstacles_activates_emergency_stop_on_collision(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 2.0
    rover.y = 2.0
    rover.radius = 0.4
    rover.obstacles = [(2.0, 2.0, 0.5)]
    rover.emergency_stop = False

    rover.detect_obstacles()

    assert rover.emergency_stop is True


def test_detect_obstacles_activates_emergency_stop_for_warning(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 2.0
    rover.y = 2.0
    rover.radius = 0.4
    rover.obstacles = [(4.0, 2.0, 0.1)]
    rover.emergency_stop = False

    rover.detect_obstacles()

    assert rover.emergency_stop is True


def test_detect_obstacles_does_not_stop_for_safe_distance(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 2.0
    rover.y = 2.0
    rover.obstacles = [(10.0, 10.0, 0.5)]
    rover.emergency_stop = False

    rover.detect_obstacles()

    assert rover.emergency_stop is False


def test_detect_obstacles_preserves_existing_emergency_stop(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.x = 2.0
    rover.y = 2.0
    rover.obstacles = [(10.0, 10.0, 0.5)]
    rover.emergency_stop = True

    rover.detect_obstacles()

    assert rover.emergency_stop is True


def test_detect_obstacles_handles_empty_environment(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = []
    rover.emergency_stop = False

    rover.detect_obstacles()

    assert rover.emergency_stop is False


def test_display_environment_reports_obstacle_count(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = [
        (1.0, 2.0, 0.5),
        (3.0, 4.0, 0.8)
    ]

    rover.display_environment()

    output = capsys.readouterr().out

    assert "Total obstacles: 2" in output
    assert "Obstacle 0:" in output
    assert "Obstacle 1:" in output


def test_display_environment_handles_empty_environment(monkeypatch, capsys):
    rover = _make_history_test_rover(monkeypatch)
    rover.obstacles = []

    rover.display_environment()

    assert "Total obstacles: 0" in capsys.readouterr().out


def test_reset_emergency_stop_clears_stop_state(monkeypatch):
    rover = _make_history_test_rover(monkeypatch)
    rover.emergency_stop = True

    rover.reset_emergency_stop()

    assert rover.emergency_stop is False


# ============================================================
# PHASE 25 — SECTION 5.7
# REPORTING AND VISUALIZATION TESTS
# ============================================================

import rover


# ------------------------------------------------------------
# Headless plotting fixture
# Prevents Matplotlib from opening GUI windows during tests.
# Records plotting calls so their behavior can be inspected.
# ------------------------------------------------------------

@pytest.fixture
def headless_plotting(monkeypatch):

    calls = {}

    class FakeAxes:
        def add_patch(self, patch):
            calls.setdefault("add_patch", []).append(patch)

    def make_recorder(name):
        def recorder(*args, **kwargs):
            calls.setdefault(name, []).append((args, kwargs))
        return recorder

    plotting_functions = [
        "figure",
        "scatter",
        "plot",
        "axis",
        "grid",
        "xlabel",
        "ylabel",
        "title",
        "legend",
        "show",
        "imshow",
        "colorbar",
        "quiver",
        "arrow"
    ]

    for name in plotting_functions:
        monkeypatch.setattr(
            rover.plt,
            name,
            make_recorder(name)
        )

    monkeypatch.setattr(
        rover.plt,
        "gca",
        lambda: FakeAxes()
    )

    monkeypatch.setattr(
        rover.plt,
        "Circle",
        lambda *args, **kwargs: object()
    )

    monkeypatch.setattr(
        rover,
        "Circle",
        lambda *args, **kwargs: object()
    )

    return calls


# ------------------------------------------------------------
# 1. DISPLAY STATUS
# ------------------------------------------------------------

def test_display_status_reports_current_rover_state(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.x = 12.5
    rover_instance.y = 8.25
    rover_instance.theta = 135.0

    rover_instance.display_status()

    output = capsys.readouterr().out

    assert "X Position: 12.50 m" in output
    assert "Y Position: 8.25 m" in output
    assert "Orientation: 135.00 degrees" in output


# ------------------------------------------------------------
# 2. PRINT MISSION HISTORY
# ------------------------------------------------------------

def test_print_mission_history_handles_empty_history(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.mission_history = []

    rover_instance.print_mission_history()

    output = capsys.readouterr().out

    assert "ROVER E9 MISSION HISTORY" in output
    assert "No mission records available." in output


def test_print_mission_history_displays_record_details(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.mission_history = [
        _valid_mission_record(
            mission_number=7,
            status="SUCCESS",
            navigation_steps=12,
            normal_movements=8,
            recovery_movements=2,
            successful_movements=10,
            failed_movements=1,
            distance_travelled=15.75,
            minimum_clearance=1.25
        )
    ]

    rover_instance.print_mission_history()

    output = capsys.readouterr().out

    assert "MISSION 7" in output
    assert "Status: SUCCESS" in output
    assert "Navigation steps: 12" in output
    assert "Normal movements: 8" in output
    assert "Recovery movements: 2" in output
    assert "Successful movements: 10" in output
    assert "Failed movements: 1" in output
    assert "15.75 m" in output
    assert "1.25 m" in output


# ------------------------------------------------------------
# 3. NAVIGATION REPORT
# ------------------------------------------------------------

def test_navigation_report_calculates_movement_statistics(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.mission_status = "SUCCESS"

    rover_instance.navigation_steps = 10
    rover_instance.normal_movements = 4
    rover_instance.recovery_movements = 2

    rover_instance.successful_movements = 6
    rover_instance.failed_movements = 4

    rover_instance.total_distance_travelled = 12.0
    rover_instance.minimum_obstacle_clearance = 1.5

    rover_instance.total_missions = 10
    rover_instance.completed_missions = 8
    rover_instance.failed_missions = 2

    rover_instance.initial_goal_distance = 10.0
    rover_instance.last_goal_x = rover_instance.x
    rover_instance.last_goal_y = rover_instance.y

    rover_instance.print_navigation_report()

    output = capsys.readouterr().out

    assert "Movement success rate: 60.00%" in output
    assert "Average distance per successful movement: 2.00 m" in output
    assert "Minimum clearance: 1.50 m" in output
    assert "Mission completion rate: 80.00%" in output
    assert "Recovery frequency: 33.33%" in output
    assert "Mission evaluation: SUCCESSFUL" in output
    assert "Reliability rating: GOOD" in output


def test_navigation_report_handles_no_movement_or_mission_data(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.mission_status = "IN_PROGRESS"

    rover_instance.successful_movements = 0
    rover_instance.failed_movements = 0
    rover_instance.recovery_movements = 0

    rover_instance.total_distance_travelled = 0.0
    rover_instance.minimum_obstacle_clearance = float("inf")

    rover_instance.total_missions = 0
    rover_instance.completed_missions = 0
    rover_instance.failed_missions = 0

    rover_instance.print_navigation_report()

    output = capsys.readouterr().out

    assert "Movement success rate: No attempts recorded." in output
    assert "Average distance: No successful movements." in output
    assert "Minimum clearance: No measurements recorded." in output
    assert "Mission completion rate: No missions recorded." in output
    assert "Recovery frequency: No movements recorded." in output
    assert "Movement efficiency: No movement recorded." in output
    assert "Mission evaluation: INCOMPLETE" in output


@pytest.mark.parametrize(
    "completed,total,expected_rating",
    [
        (9, 10, "EXCELLENT"),
        (7, 10, "GOOD"),
        (5, 10, "FAIR"),
        (4, 10, "POOR")
    ]
)
def test_navigation_report_assigns_correct_reliability_rating(
    monkeypatch,
    capsys,
    completed,
    total,
    expected_rating
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.total_missions = total
    rover_instance.completed_missions = completed
    rover_instance.failed_missions = total - completed

    rover_instance.print_navigation_report()

    output = capsys.readouterr().out

    assert f"Reliability rating: {expected_rating}" in output


@pytest.mark.parametrize(
    "status,expected_evaluation",
    [
        ("SUCCESS", "Mission evaluation: SUCCESSFUL"),
        ("FAILED", "Mission evaluation: UNSUCCESSFUL"),
        ("IN_PROGRESS", "Mission evaluation: INCOMPLETE")
    ]
)
def test_navigation_report_evaluates_mission_status(
    monkeypatch,
    capsys,
    status,
    expected_evaluation
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.mission_status = status

    rover_instance.print_navigation_report()

    output = capsys.readouterr().out

    assert expected_evaluation in output


# ------------------------------------------------------------
# 4. LIDAR SCAN VISUALIZATION
# ------------------------------------------------------------

def test_plot_lidar_scan_draws_beams_and_detected_points(
    monkeypatch,
    headless_plotting
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.x = 2.0
    rover_instance.y = 3.0
    rover_instance.theta = 90.0

    rover_instance.obstacles = [
        (5.0, 3.0, 0.5)
    ]

    scan = {
        0: 2.0,
        90: rover_instance.lidar_range
    }

    rover_instance.plot_lidar_scan(scan)

    calls = headless_plotting

    assert len(calls["plot"]) == 2
    assert len(calls["scatter"]) == 2
    assert len(calls["add_patch"]) == 1
    assert len(calls["show"]) == 1

    first_beam = calls["plot"][0][0]

    assert first_beam[0] == [2.0, 2.0]
    assert first_beam[1][0] == pytest.approx(3.0)
    assert first_beam[1][1] == pytest.approx(5.0)


# ------------------------------------------------------------
# 5. POINT-CLOUD VISUALIZATION
# ------------------------------------------------------------

def test_plot_point_cloud_displays_detected_points(
    monkeypatch,
    headless_plotting
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.obstacles = [
        (5.0, 5.0, 1.0)
    ]

    points = [
        (3.0, 4.0),
        (6.0, 7.0)
    ]

    rover_instance.plot_point_cloud(points)

    calls = headless_plotting

    assert len(calls["scatter"]) == 2
    assert len(calls["add_patch"]) == 1
    assert len(calls["show"]) == 1

    point_cloud_call = calls["scatter"][1][0]

    assert point_cloud_call[0] == [3.0, 6.0]
    assert point_cloud_call[1] == [4.0, 7.0]


def test_plot_point_cloud_handles_empty_point_cloud(
    monkeypatch,
    headless_plotting
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.obstacles = []

    rover_instance.plot_point_cloud([])

    calls = headless_plotting

    # Only the rover itself should be plotted.
    assert len(calls["scatter"]) == 1
    assert len(calls["show"]) == 1


# ------------------------------------------------------------
# 6. PROBABILITY MAP VISUALIZATION
# ------------------------------------------------------------

def test_plot_probability_map_converts_log_odds_to_probabilities(
    monkeypatch,
    headless_plotting
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.create_occupancy_grid()

    rover_instance.log_odds_grid[0, 0] = 0.0
    rover_instance.log_odds_grid[0, 1] = 5.0
    rover_instance.log_odds_grid[0, 2] = -5.0

    rover_instance.path_x = [1.0, 2.0]
    rover_instance.path_y = [1.0, 2.0]

    rover_instance.plot_probability_map()

    calls = headless_plotting

    assert len(calls["imshow"]) == 1
    assert len(calls["show"]) == 1

    probability_grid = calls["imshow"][0][0][0]

    assert probability_grid[0, 0] == pytest.approx(0.5)
    assert probability_grid[0, 1] == pytest.approx(
        1.0 / (1.0 + math.exp(-5.0))
    )
    assert probability_grid[0, 2] == pytest.approx(
        1.0 / (1.0 + math.exp(5.0))
    )


# ------------------------------------------------------------
# 7. OCCUPANCY GRID VISUALIZATION
# ------------------------------------------------------------

def test_plot_occupancy_grid_displays_map_and_statistics(
    monkeypatch,
    capsys,
    headless_plotting
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.create_occupancy_grid()

    rover_instance.occupancy_grid[0, 0] = -1
    rover_instance.occupancy_grid[0, 1] = 0
    rover_instance.occupancy_grid[0, 2] = 1

    rover_instance.path_x = [1.0, 2.0]
    rover_instance.path_y = [1.0, 2.0]

    rover_instance.plot_occupancy_grid()

    output = capsys.readouterr().out
    calls = headless_plotting

    assert len(calls["imshow"]) == 1
    assert len(calls["show"]) == 1

    displayed_grid = calls["imshow"][0][0][0]

    assert displayed_grid is rover_instance.occupancy_grid

    assert "Unknown cells: 1598" in output
    assert "Free cells: 1" in output
    assert "Occupied cells: 1" in output
    assert "Total cells: 1600" in output


# ------------------------------------------------------------
# 8. TRAJECTORY VISUALIZATION
# ------------------------------------------------------------

def test_plot_trajectory_draws_rover_and_candidate_paths(
    monkeypatch,
    headless_plotting
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.x = 3.0
    rover_instance.y = 4.0
    rover_instance.theta = 90.0

    rover_instance.path_x = [1.0, 2.0, 3.0]
    rover_instance.path_y = [1.0, 2.0, 4.0]
    rover_instance.path_theta = [0.0, 45.0, 90.0]

    rover_instance.candidate_paths = {
        30: [(3.0, 4.0), (4.0, 5.0)],
        -30: [(3.0, 4.0), (4.0, 3.0)]
    }

    rover_instance.selected_direction = 30

    rover_instance.obstacles = [
        (6.0, 6.0, 0.5)
    ]

    rover_instance.plot_trajectory()

    calls = headless_plotting

    assert len(calls["plot"]) == 3
    assert len(calls["quiver"]) == 1
    assert len(calls["scatter"]) == 2
    assert len(calls["arrow"]) == 1
    assert len(calls["add_patch"]) == 2

    candidate_labels = [
        call[1].get("label")
        for call in calls["plot"]
    ]

    assert "Selected candidate (30°)" in candidate_labels
    assert "Rejected candidate (-30°)" in candidate_labels


def test_plot_trajectory_handles_multiple_heading_samples(
    monkeypatch,
    headless_plotting
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.path_x = list(range(20))
    rover_instance.path_y = list(range(20))
    rover_instance.path_theta = [0.0] * 20

    rover_instance.candidate_paths = {}
    rover_instance.obstacles = []

    rover_instance.plot_trajectory()

    calls = headless_plotting

    assert len(calls["quiver"]) == 1

    quiver_call = calls["quiver"][0][0]

    # Twenty trajectory samples should be represented
    # by approximately ten heading arrows.
    assert len(quiver_call[0]) == 10
    assert len(quiver_call[1]) == 10


# ============================================================
# PHASE 25 — FINAL COVERAGE BATCH
# Remaining execution paths and error handling
# ============================================================


# ------------------------------------------------------------
# 1. STEERING CONTROLLER
# ------------------------------------------------------------

def test_steer_to_heading_changes_rover_heading(monkeypatch):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.theta = 0.0

    result = rover_instance.steer_to_heading(90.0)

    assert result is True
    assert rover_instance.theta == pytest.approx(90.0)


def test_steer_to_heading_handles_negative_target_angle(monkeypatch):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.theta = 0.0

    result = rover_instance.steer_to_heading(-90.0)

    assert result is True
    assert rover_instance.theta == pytest.approx(270.0)


def test_steer_to_heading_rejects_emergency_stop(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.theta = 45.0
    rover_instance.emergency_stop = True

    result = rover_instance.steer_to_heading(90.0)

    output = capsys.readouterr().out

    assert result is False
    assert rover_instance.theta == 45.0
    assert "Steering blocked" in output


# ------------------------------------------------------------
# 2. CANDIDATE PATH EXECUTION
# ------------------------------------------------------------

def test_execute_candidate_path_rejects_none_candidate(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    result = rover_instance.execute_candidate_path(None)

    output = capsys.readouterr().out

    assert result is False
    assert "Invalid or unsafe candidate" in output


def test_execute_candidate_path_rejects_unsafe_candidate(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    candidate = {
        "safe": False,
        "end_x": 8.0,
        "end_y": 4.0
    }

    result = rover_instance.execute_candidate_path(candidate)

    output = capsys.readouterr().out

    assert result is False
    assert "Invalid or unsafe candidate" in output


def test_execute_candidate_path_rejects_emergency_stop(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.emergency_stop = True

    candidate = {
        "safe": True,
        "end_x": 8.0,
        "end_y": 4.0
    }

    result = rover_instance.execute_candidate_path(candidate)

    output = capsys.readouterr().out

    assert result is False
    assert "Execution blocked" in output


def test_execute_candidate_path_rejects_failed_safety_check(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover_instance,
        "is_path_fully_safe",
        lambda *args: False
    )

    candidate = {
        "safe": True,
        "end_x": 8.0,
        "end_y": 4.0
    }

    result = rover_instance.execute_candidate_path(candidate)

    output = capsys.readouterr().out

    assert result is False
    assert "Safety check failed" in output
    assert rover_instance.x == 7.0
    assert rover_instance.y == 4.0


def test_execute_candidate_path_rejects_failed_steering(
    monkeypatch
):

    rover_instance = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover_instance,
        "is_path_fully_safe",
        lambda *args: True
    )

    monkeypatch.setattr(
        rover_instance,
        "steer_to_heading",
        lambda angle: False
    )

    candidate = {
        "safe": True,
        "end_x": 8.0,
        "end_y": 4.0
    }

    result = rover_instance.execute_candidate_path(candidate)

    assert result is False
    assert rover_instance.x == 7.0
    assert rover_instance.y == 4.0


def test_execute_candidate_path_detects_incomplete_movement(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover_instance,
        "is_path_fully_safe",
        lambda *args: True
    )

    monkeypatch.setattr(
        rover_instance,
        "move_forward",
        lambda distance: None
    )

    candidate = {
        "safe": True,
        "end_x": 8.0,
        "end_y": 4.0
    }

    result = rover_instance.execute_candidate_path(candidate)

    output = capsys.readouterr().out

    assert result is False
    assert "Destination not reached" in output
    assert rover_instance.total_distance_travelled == 0.0


def test_execute_candidate_path_successfully_reaches_destination(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover_instance,
        "is_path_fully_safe",
        lambda *args: True
    )

    candidate = {
        "safe": True,
        "end_x": 8.0,
        "end_y": 4.0
    }

    result = rover_instance.execute_candidate_path(candidate)

    output = capsys.readouterr().out

    assert result is True
    assert rover_instance.x == pytest.approx(8.0)
    assert rover_instance.y == pytest.approx(4.0)
    assert rover_instance.total_distance_travelled == pytest.approx(1.0)
    assert "PATH EXECUTION SUCCESSFUL" in output


# ------------------------------------------------------------
# 3. LOCAL PATH PLANNER
# ------------------------------------------------------------

def test_plan_local_path_returns_selected_safe_candidate(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    candidates = [
        {"angle": 0, "safe": True},
        {"angle": 30, "safe": True}
    ]

    selected = candidates[0]

    monkeypatch.setattr(
        rover_instance,
        "generate_candidate_paths",
        lambda distance: candidates
    )

    monkeypatch.setattr(
        rover_instance,
        "select_best_candidate",
        lambda values: selected
    )

    result = rover_instance.plan_local_path(2.0)

    output = capsys.readouterr().out

    assert result is selected
    assert "LOCAL PATH PLANNING SUCCESSFUL" in output


def test_plan_local_path_handles_no_safe_candidate(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    monkeypatch.setattr(
        rover_instance,
        "generate_candidate_paths",
        lambda distance: []
    )

    monkeypatch.setattr(
        rover_instance,
        "select_best_candidate",
        lambda candidates: None
    )

    result = rover_instance.plan_local_path(2.0)

    output = capsys.readouterr().out

    assert result is None
    assert "PLANNING FAILED" in output


# ------------------------------------------------------------
# 4. POSITION PREDICTION
# ------------------------------------------------------------

@pytest.mark.parametrize(
    "heading,expected_x,expected_y",
    [
        (0.0, 9.0, 4.0),
        (90.0, 7.0, 6.0),
        (180.0, 5.0, 4.0),
        (270.0, 7.0, 2.0)
    ]
)
def test_predict_position_handles_cardinal_headings(
    monkeypatch,
    heading,
    expected_x,
    expected_y
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.x = 7.0
    rover_instance.y = 4.0
    rover_instance.theta = heading

    result = rover_instance.predict_position(2.0)

    assert result[0] == pytest.approx(expected_x)
    assert result[1] == pytest.approx(expected_y)


def test_predict_position_does_not_modify_rover_state(monkeypatch):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.x = 7.0
    rover_instance.y = 4.0
    rover_instance.theta = 45.0

    original_state = (
        rover_instance.x,
        rover_instance.y,
        rover_instance.theta
    )

    rover_instance.predict_position(5.0)

    assert (
        rover_instance.x,
        rover_instance.y,
        rover_instance.theta
    ) == original_state


# ------------------------------------------------------------
# 5. OCCUPANCY MAP UPDATE ORCHESTRATION
# ------------------------------------------------------------

def test_update_occupancy_map_calls_mapping_stages_in_order(
    monkeypatch,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    calls = []

    scan = {
        0: 2.0,
        90: 3.0
    }

    points = [
        (9.0, 4.0),
        (7.0, 7.0)
    ]

    monkeypatch.setattr(
        rover_instance,
        "lidar_scan",
        lambda resolution: (
            calls.append(("scan", resolution)) or scan
        )
    )

    monkeypatch.setattr(
        rover_instance,
        "lidar_point_cloud",
        lambda received_scan: (
            calls.append(("point_cloud", received_scan)) or points
        )
    )

    monkeypatch.setattr(
        rover_instance,
        "mark_obstacles",
        lambda received_points: (
            calls.append(("obstacles", received_points))
        )
    )

    monkeypatch.setattr(
        rover_instance,
        "mark_free_space",
        lambda received_scan: (
            calls.append(("free_space", received_scan))
        )
    )

    rover_instance.update_occupancy_map(resolution=5)

    output = capsys.readouterr().out

    assert [call[0] for call in calls] == [
        "scan",
        "point_cloud",
        "obstacles",
        "free_space"
    ]

    assert calls[0][1] == 5
    assert calls[1][1] is scan
    assert calls[2][1] is points
    assert calls[3][1] is scan

    assert "Detected LiDAR points: 2" in output
    assert "OCCUPANCY MAP UPDATED" in output


# ------------------------------------------------------------
# 6. MISSION HISTORY EXPORT CLEANUP FAILURE
# ------------------------------------------------------------

def test_export_mission_history_reports_cleanup_failure(
    monkeypatch,
    tmp_path,
    capsys
):

    rover_instance = _make_history_test_rover(monkeypatch)

    rover_instance.mission_history = [
        _valid_mission_record()
    ]

    target_file = tmp_path / "mission_history.json"

    def fail_replace(source, destination):
        raise OSError("Simulated replacement failure")

    def fail_remove(filename):
        raise OSError("Simulated cleanup failure")

    monkeypatch.setattr(
        rover.os,
        "replace",
        fail_replace
    )

    monkeypatch.setattr(
        rover.os.path,
        "exists",
        lambda filename: True
    )

    monkeypatch.setattr(
        rover.os,
        "remove",
        fail_remove
    )

    result = rover_instance.export_mission_history(
        str(target_file)
    )

    output = capsys.readouterr().out

    assert result is False
    assert "MISSION HISTORY EXPORT ERROR" in output
    assert "Simulated replacement failure" in output
    assert "Mission history remains available in memory." in output
    assert "Temporary file cleanup failed." in output
