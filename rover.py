
import math
import numpy as np
import json
import os
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


class Rover:

    def __init__(self, x=7.0, y=4.0, theta=0.0, obstacles=None):
        # Initial rover state
        self.x = x
        self.y = y
        self.theta = theta

        # Record the rover's trajectory
        self.path_x = [self.x]
        self.path_y = [self.y]
        self.path_theta = [self.theta]

        if obstacles is None:
            self.obstacles = [
                (9.0, 5.0, 0.5),
                (11.0, 7.0, 0.8),
                (8.0, 8.0, 0.6)
            ]
        else:
            self.obstacles = obstacles

        self.lidar_range = 10.0
        self.emergency_stop = False
        self.radius = 0.4
        self.candidate_paths = {}
        self.last_checked_path = []
        self.selected_direction = None
        # Autonomous navigation diagnostics
        self.navigation_steps = 0
        self.normal_movements = 0
        self.recovery_movements = 0
        self.successful_movements = 0
        self.failed_movements = 0
        self.total_distance_travelled = 0.0
        self.minimum_obstacle_clearance = float("inf")
        self.mission_status = "NOT STARTED"   
        # Mission performance tracking
        self.total_missions = 0
        self.completed_missions = 0
        self.failed_missions = 0     
        # Individual mission history
        self.mission_history = []  
        self.load_mission_history()      

    def lidar_measure(self, angle):

        global_angle = self.theta + angle
        angle_rad = math.radians(global_angle)

        direction_x = math.cos(angle_rad)
        direction_y = math.sin(angle_rad)

        nearest_distance = self.lidar_range

        for obstacle in self.obstacles:

            obstacle_x, obstacle_y, obstacle_radius = obstacle

            dx = obstacle_x - self.x
            dy = obstacle_y - self.y

            projection = (
                dx * direction_x +
                dy * direction_y
            )

            # Obstacle is behind the laser
            if projection < 0:
                continue

            perpendicular_squared = (
                dx**2 + dy**2 - projection**2
            )

            # Laser misses the obstacle
            if perpendicular_squared > obstacle_radius**2:
                continue

            offset = math.sqrt(
                obstacle_radius**2 - perpendicular_squared
            )

            intersection_distance = projection - offset

            if 0 <= intersection_distance < nearest_distance:
                nearest_distance = intersection_distance

        return nearest_distance

    def lidar_scan(self, resolution=10):

        scan = {}

        for angle in range(0, 360, resolution):

            distance = self.lidar_measure(angle)

            scan[angle] = distance

        return scan

    def lidar_point_cloud(self, scan):

        points = []

        for angle, distance in scan.items():

            # Ignore measurements with no obstacle detected
            if distance >= self.lidar_range:
                continue

            global_angle = self.theta + angle
            angle_rad = math.radians(global_angle)

            point_x = self.x + distance * math.cos(angle_rad)
            point_y = self.y + distance * math.sin(angle_rad)

            points.append((point_x, point_y))

        return points

    def plot_lidar_scan(self, scan):

        plt.figure(figsize=(8, 8))

        # Draw obstacles
        for obstacle in self.obstacles:

            obstacle_x, obstacle_y, obstacle_radius = obstacle

            circle = plt.Circle(
                (obstacle_x, obstacle_y),
                obstacle_radius,
                color="red",
                alpha=0.5
            )

            plt.gca().add_patch(circle)

        # Draw rover
        plt.scatter(
            self.x,
            self.y,
            color="blue",
            s=100,
            label="Rover"
        )

        # Draw LiDAR beams
        for angle, distance in scan.items():

            global_angle = self.theta + angle
            angle_rad = math.radians(global_angle)

            end_x = self.x + distance * math.cos(angle_rad)
            end_y = self.y + distance * math.sin(angle_rad)

            plt.plot(
                [self.x, end_x],
                [self.y, end_y],
                color="green",
                alpha=0.3
            )

            if distance < self.lidar_range:

                plt.scatter(
                    end_x,
                    end_y,
                    color="orange",
                    s=20
                )

        plt.axis("equal")
        plt.grid(True)
        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.title("Rover 360-Degree LiDAR Scan")
        plt.legend()

        plt.show()


    def plot_point_cloud(self, points):

        plt.figure(figsize=(8, 8))

        # Draw rover
        plt.scatter(
            self.x, self.y,
            color="blue",
            s=150,
            label="Rover"
        )

        # Draw detected LiDAR points
        if points:
            point_x = [point[0] for point in points]
            point_y = [point[1] for point in points]

            plt.scatter(
                point_x,
                point_y,
                color="green",
                s=40,
                label="LiDAR Points"
            )

        # Draw actual obstacles for comparison
        for obstacle in self.obstacles:

            obstacle_x, obstacle_y, obstacle_radius = obstacle

            circle = plt.Circle(
                (obstacle_x, obstacle_y),
                obstacle_radius,
                color="red",
                alpha=0.3
            )

            plt.gca().add_patch(circle)

        plt.axis("equal")
        plt.grid(True)
        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.title("2D LiDAR Point Cloud")
        plt.legend()

        plt.show()

    def create_occupancy_grid(self):

        self.map_size = 20.0
        self.cell_size = 0.5

        self.grid_width = int(self.map_size / self.cell_size)
        self.grid_height = int(self.map_size / self.cell_size)

        self.occupancy_grid = np.full(
            (self.grid_height, self.grid_width),
            -1
        )
        # Initialize probabilistic occupancy grid
        self.log_odds_grid = np.zeros(
            (self.grid_height, self.grid_width)
        )

        # Sensor evidence parameters
        self.occupied_log_odds = math.log(0.9 / 0.1)
        self.free_log_odds = math.log(0.3 / 0.7)

        print("\n===== OCCUPANCY GRID CREATED =====")
        print("Map width:", self.grid_width, "cells")
        print("Map height:", self.grid_height, "cells")
        print("Cell size:", self.cell_size, "m")
        print("Initial state: Unknown")

    def world_to_grid(self, x, y):

        grid_x = int(x / self.cell_size)
        grid_y = int(y / self.cell_size)

        return grid_x, grid_y

    def bresenham_line(self, x0, y0, x1, y1):

        cells = []

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        error = dx - dy

        while True:

            cells.append((x0, y0))

            if x0 == x1 and y0 == y1:
                break

            error2 = 2 * error

            if error2 > -dy:
                error -= dy
                x0 += sx

            if error2 < dx:
                error += dx
                y0 += sy

        return cells

    def supercover_line(self, x0, y0, x1, y1):
        cells = []

        dx = x1 - x0
        dy = y1 - y0

        nx = abs(dx)
        ny = abs(dy)

        sign_x = 1 if dx > 0 else -1
        sign_y = 1 if dy > 0 else -1

        x = x0
        y = y0

        ix = 0
        iy = 0

        cells.append((x, y))

        while ix < nx or iy < ny:

            decision = (1 + 2 * ix) * ny - (1 + 2 * iy) * nx

            if decision == 0 and ix < nx and iy < ny:

                # The line crosses an exact grid corner.
                cells.append((x + sign_x, y))
                cells.append((x, y + sign_y))

                x += sign_x
                y += sign_y

                ix += 1
                iy += 1

                cells.append((x, y))

            elif decision < 0:

                x += sign_x
                ix += 1

                cells.append((x, y))

            else:

                y += sign_y
                iy += 1

                cells.append((x, y))

        # Remove duplicates while preserving traversal order.
        return list(dict.fromkeys(cells))

    def log_odds_to_probability(self, log_odds):
        probability = 1.0 / (1.0 + math.exp(-log_odds))
        return probability

    def update_cell_log_odds(self, grid_x, grid_y, occupied):

        # Check grid boundaries
        if not (0 <= grid_x < self.grid_width and
                0 <= grid_y < self.grid_height):
            return

        # Add sensor evidence
        if occupied:
            self.log_odds_grid[grid_y, grid_x] += self.occupied_log_odds
        else:
            self.log_odds_grid[grid_y, grid_x] += self.free_log_odds

        # Limit accumulated evidence
        self.log_odds_grid[grid_y, grid_x] = np.clip(
            self.log_odds_grid[grid_y, grid_x],
            -5.0,
            5.0
        )

    def plot_probability_map(self):

        # Convert log-odds into occupancy probabilities
        probability_grid = 1.0 / (
            1.0 + np.exp(-self.log_odds_grid)
        )

        plt.figure(figsize=(8, 8))

        plt.imshow(
            probability_grid,
            origin="lower",
            extent=[
                0, self.map_size,
                0, self.map_size
            ],
            cmap="gray",
            vmin=0.0,
            vmax=1.0
        )

        # Plot rover trajectory
        plt.plot(
            self.path_x,
            self.path_y,
            color="blue",
            linewidth=2,
            label="Rover trajectory"
        )

        # Mark current rover position
        plt.scatter(
            self.x,
            self.y,
            color="red",
            s=80,
            label="Current rover position"
        )

        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.title("Probabilistic Occupancy Map")

        plt.colorbar(
            label="Occupancy Probability"
        )

        plt.legend()
        plt.grid(False)
        plt.axis("equal")

        plt.show()

    def classify_cell(self, grid_x, grid_y):

        probability = self.log_odds_to_probability(
            self.log_odds_grid[grid_y, grid_x]
        )

        if probability <= 0.30 or math.isclose(
            probability, 0.30, abs_tol=1e-9
        ):
            return "FREE"

        elif probability < 0.65:
            return "UNCERTAIN"

        else:
            return "OCCUPIED"


    def is_position_navigable(self, x, y):

        # Convert world coordinates to grid coordinates
        grid_x, grid_y = self.world_to_grid(x, y)

        # Check map boundaries
        if not (
            0 <= grid_x < self.grid_width
            and 0 <= grid_y < self.grid_height
        ):
            return False

        # Classify the map cell
        classification = self.classify_cell(
            grid_x,
            grid_y
        )

        # Only FREE cells are navigable
        return classification == "FREE"

    def is_path_navigable(self, start_x, start_y, end_x, end_y):

        # Convert start and destination to grid coordinates
        start_grid_x, start_grid_y = self.world_to_grid(
            start_x, start_y
        )

        end_grid_x, end_grid_y = self.world_to_grid(
            end_x, end_y
        )

        # Find all cells crossed by the path
        cells = self.supercover_line(
            start_grid_x,
            start_grid_y,
            end_grid_x,
            end_grid_y
        )

        # Check every cell
        for grid_x, grid_y in cells:

            if not (
                0 <= grid_x < self.grid_width
                and 0 <= grid_y < self.grid_height
            ):
                return False

            classification = self.classify_cell(
                grid_x, grid_y
            )

            if classification != "FREE":
                return False

        return True

    def get_inflated_obstacles(self):

        inflated_obstacles = []

        for obstacle in self.obstacles:

            obstacle_x, obstacle_y, obstacle_radius = obstacle

            inflated_radius = obstacle_radius + self.radius

            inflated_obstacles.append(
                (
                    obstacle_x,
                    obstacle_y,
                    inflated_radius
                )
            )

        return inflated_obstacles

    def is_position_footprint_safe(self, x, y):

        inflated_obstacles = self.get_inflated_obstacles()

        for obstacle in inflated_obstacles:

            obstacle_x, obstacle_y, inflated_radius = obstacle

            distance = math.sqrt(
                (x - obstacle_x)**2 +
                (y - obstacle_y)**2
            )

            safety_boundary = inflated_radius + 0.5

            if (
                distance < safety_boundary
                or math.isclose(
                    distance,
                    safety_boundary,
                    rel_tol=1e-9,
                    abs_tol=1e-9
                )
            ):
                return False

        return True


    def is_path_footprint_safe(self, start_x, start_y, end_x, end_y):

        # Calculate path length
        distance = math.sqrt(
            (end_x - start_x)**2 +
            (end_y - start_y)**2
        )

        # Sample the path every 0.1 metres
        step_size = 0.1

        steps = max(1, math.ceil(distance / step_size))

        # Check every sampled position
        for step in range(steps + 1):

            ratio = step / steps

            x = start_x + ratio * (end_x - start_x)
            y = start_y + ratio * (end_y - start_y)

            if not self.is_position_footprint_safe(x, y):
                return False

        return True

    def is_path_fully_safe(
        self, start_x, start_y, end_x, end_y
    ):

        print("\n===== UNIFIED PATH SAFETY CHECK =====")

        # Check 1: Probabilistic map
        map_safe = self.is_path_navigable(
            start_x, start_y,
            end_x, end_y
        )

        print("Probabilistic map check:", map_safe)

        if not map_safe:
            print("PATH REJECTED: Unsafe map cells.")
            return False

        # Check 2: Rover physical footprint
        footprint_safe = self.is_path_footprint_safe(
            start_x, start_y,
            end_x, end_y
        )

        print("Rover footprint check:", footprint_safe)

        if not footprint_safe:
            print("PATH REJECTED: Physical collision risk.")
            return False

        print("PATH ACCEPTED: All safety checks passed.")

        return True

    def evaluate_candidate_path(self, angle, distance):
        angle_rad = math.radians(angle)

        end_x = self.x + distance * math.cos(angle_rad)
        end_y = self.y + distance * math.sin(angle_rad)

        safe = self.is_path_fully_safe(
            self.x,
            self.y,
            end_x,
            end_y
        )

        return {
            "angle": angle,
            "end_x": end_x,
            "end_y": end_y,
            "safe": safe
        }

    def generate_candidate_paths(self, distance):
        angles = [0, 30, -30, 60, -60, 90, -90]

        candidates = []

        print("\n===== EVALUATING CANDIDATE PATHS =====")

        for angle in angles:
            print(f"\n--- Direction: {angle} degrees ---")

            candidate = self.evaluate_candidate_path(
                angle,
                distance
            )

            candidates.append(candidate)

        return candidates

    def generate_recovery_candidates(self, distance):

        recovery_angles = [
            15, -15,
            45, -45,
            90, -90,
            135, -135,
            180
        ]

        candidates = []

        print("\n===== GENERATING RECOVERY CANDIDATES =====")

        for angle in recovery_angles:

            angle_rad = math.radians(angle)

            end_x = self.x + distance * math.cos(angle_rad)
            end_y = self.y + distance * math.sin(angle_rad)

            safe = self.is_path_fully_safe(
                self.x,
                self.y,
                end_x,
                end_y
            )

            candidate = {
                "angle": angle,
                "end_x": end_x,
                "end_y": end_y,
                "safe": safe
            }

            candidates.append(candidate)

            print(
                f"Direction: {angle:>4} degrees | "
                f"Safe: {safe}"
            )

        return candidates


    def select_recovery_candidate(
        self,
        candidates,
        goal_x=None,
        goal_y=None
    ):

        safe_candidates = [
            candidate
            for candidate in candidates
            if candidate["safe"]
        ]

        if not safe_candidates:
            print("\nNO SAFE RECOVERY DIRECTION FOUND!")
            return None

        # Backward compatibility:
        # Without a goal, select the smallest steering angle.
        if goal_x is None or goal_y is None:

            best_candidate = min(
                safe_candidates,
                key=lambda candidate: abs(candidate["angle"])
            )

        else:
            current_distance = self.calculate_goal_distance(
                self.x,
                self.y,
                goal_x,
                goal_y
            )

            improving_candidates = []

            for candidate in safe_candidates:

                candidate_distance = self.calculate_goal_distance(
                    candidate["end_x"],
                    candidate["end_y"],
                    goal_x,
                    goal_y
                )

                progress = current_distance - candidate_distance

                if progress >= 0.05 or math.isclose(
                    progress,
                    0.05,
                    rel_tol=0.0,
                    abs_tol=1e-9
                ):
                    candidate["recovery_progress"] = progress
                    improving_candidates.append(candidate)

            if not improving_candidates:
                print("\nNO RECOVERY DIRECTION MAKES SUFFICIENT GOAL PROGRESS!")
                return None

            best_candidate = max(
                improving_candidates,
                key=lambda candidate: candidate["recovery_progress"]
            )

        print("\n===== RECOVERY DIRECTION SELECTED =====")
        print("Selected angle:", best_candidate["angle"])

        if "recovery_progress" in best_candidate:
            print(
                "Goal progress:",
                f"{best_candidate['recovery_progress']:.2f} m"
            )

        print(
            "Destination:",
            f"({best_candidate['end_x']:.2f}, "
            f"{best_candidate['end_y']:.2f})"
        )

        return best_candidate



    def attempt_recovery(
        self,
        distance=1.0,
        goal_x=None,
        goal_y=None
    ):

        print("\n===== ROVER RECOVERY STARTED =====")

        if self.emergency_stop:
            print("RECOVERY ABORTED: Emergency stop active.")
            return False

        candidates = self.generate_recovery_candidates(distance)

        selected = self.select_recovery_candidate(
            candidates,
            goal_x,
            goal_y
        )

        if selected is None:
            print("RECOVERY FAILED: No suitable escape direction.")
            return False

        success = self.execute_candidate_path(selected)

        if success:
            print("\n===== RECOVERY SUCCESSFUL =====")
            return True

        print("\nRECOVERY FAILED: Movement execution unsuccessful.")
        return False


    def select_best_candidate(self, candidates):
        safe_candidates = [
            candidate
            for candidate in candidates
            if candidate["safe"]
        ]

        if not safe_candidates:
            print("\nNO SAFE PATH FOUND!")
            return None

        best_candidate = min(
            safe_candidates,
            key=lambda candidate: abs(candidate["angle"])
        )

        print("\n===== BEST CANDIDATE SELECTED =====")
        print("Selected angle:", best_candidate["angle"])
        print(
            "Destination:",
            f"({best_candidate['end_x']:.2f}, "
            f"{best_candidate['end_y']:.2f})"
        )

        return best_candidate

    def calculate_turn_angle(self, target_angle):
        difference = (target_angle - self.theta + 180) % 360 - 180

        return difference

    def calculate_goal_distance(self, x, y, goal_x, goal_y):
        distance = math.hypot(
            goal_x - x,
            goal_y - y
        )

        return distance

    def has_reached_goal(self, goal_x, goal_y, tolerance=0.3):

        distance = self.calculate_goal_distance(
            self.x,
            self.y,
            goal_x,
            goal_y
        )

        reached = distance <= tolerance

        print("\n===== GOAL REACHED CHECK =====")
        print(f"Distance remaining: {distance:.2f} m")
        print(f"Arrival tolerance: {tolerance:.2f} m")
        print("Goal reached:", reached)

        return reached

    def has_made_progress(
        self,
        previous_distance,
        goal_x,
        goal_y,
        minimum_progress=0.05
    ):

        current_distance = self.calculate_goal_distance(
            self.x,
            self.y,
            goal_x,
            goal_y
        )

        progress = previous_distance - current_distance

        made_progress = (
            progress >= minimum_progress
            or math.isclose(
                progress,
                minimum_progress,
                rel_tol=1e-9,
                abs_tol=1e-9
            )
        )

        print("\n===== NAVIGATION PROGRESS CHECK =====")
        print(f"Previous distance: {previous_distance:.2f} m")
        print(f"Current distance: {current_distance:.2f} m")
        print(f"Progress: {progress:.2f} m")
        print("Meaningful progress:", made_progress)

        return made_progress

    def evaluate_goal_progress(
        self,
        candidate,
        goal_x,
        goal_y
    ):
        current_distance = self.calculate_goal_distance(
            self.x,
            self.y,
            goal_x,
            goal_y
        )

        candidate_distance = self.calculate_goal_distance(
            candidate["end_x"],
            candidate["end_y"],
            goal_x,
            goal_y
        )

        progress = current_distance - candidate_distance

        return {
            "angle": candidate["angle"],
            "current_distance": current_distance,
            "candidate_distance": candidate_distance,
            "progress": progress,
            "safe": candidate["safe"],
            "end_x": candidate["end_x"],
            "end_y": candidate["end_y"]
        }

    def evaluate_goal_candidates(
        self,
        candidates,
        goal_x,
        goal_y
    ):
        evaluated_candidates = []

        print("\n===== GOAL-AWARE CANDIDATE EVALUATION =====")

        for candidate in candidates:

            result = self.evaluate_goal_progress(
                candidate,
                goal_x,
                goal_y
            )

            evaluated_candidates.append(result)

            print(
                f"Direction: {result['angle']:>4} degrees | "
                f"Progress: {result['progress']:+.2f} m | "
                f"Safe: {result['safe']}"
            )

        return evaluated_candidates

    def select_goal_candidate(self, evaluated_candidates):

        minimum_progress = 0.05

        useful_candidates = [
            candidate
            for candidate in evaluated_candidates
            if candidate["safe"]
            and candidate["progress"] >= minimum_progress
        ]

        if not useful_candidates:
            print("\nNO SAFE CANDIDATE MAKES SUFFICIENT GOAL PROGRESS!")
            return None

        best_candidate = max(
            useful_candidates,
            key=lambda candidate: candidate["progress"]
        )

        print("\n===== BEST GOAL CANDIDATE =====")
        print("Selected direction:", best_candidate["angle"])
        print(
            "Goal progress:",
            f"{best_candidate['progress']:.2f} m"
        )

        return best_candidate

    def plan_goal_directed_path(self, distance, goal_x, goal_y):

        print("\n===== GOAL-DIRECTED PATH PLANNER =====")

        candidates = self.generate_candidate_paths(distance)

        evaluated_candidates = self.evaluate_goal_candidates(
            candidates,
            goal_x,
            goal_y
        )

        selected_candidate = self.select_goal_candidate(
            evaluated_candidates
        )

        if selected_candidate is None:
            print("PLANNING FAILED: No safe progress toward goal.")
            return None

        print("\nGOAL-DIRECTED PLAN CREATED.")
        return selected_candidate

    def navigate_to_goal(
        self,
        goal_x,
        goal_y,
        step_distance=3.0,
        tolerance=0.3,
        max_steps=20
    ):

        if (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, int)
        ):
            raise TypeError("max_steps must be an integer")

        if max_steps < 0:
            raise ValueError("max_steps cannot be negative")

        if (
            isinstance(goal_x, bool)
            or not isinstance(goal_x, (int, float))
            or isinstance(goal_y, bool)
            or not isinstance(goal_y, (int, float))
        ):
            raise TypeError("Goal coordinates must be numeric")

        if not (
            math.isfinite(goal_x)
            and math.isfinite(goal_y)
        ):
            raise ValueError("Goal coordinates must be finite")

        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
        ):
            raise TypeError("tolerance must be numeric")

        if not math.isfinite(tolerance):
            raise ValueError("tolerance must be finite")

        if tolerance < 0:
            raise ValueError("tolerance cannot be negative")

        if (
            isinstance(step_distance, bool)
            or not isinstance(step_distance, (int, float))
        ):
            raise TypeError("step_distance must be numeric")

        if not math.isfinite(step_distance):
            raise ValueError("step_distance must be finite")

        if step_distance <= 0:
            raise ValueError("step_distance must be greater than zero")

        if not (
            math.isfinite(self.x)
            and math.isfinite(self.y)
        ):
            raise ValueError("Rover position must be finite")

        if not math.isfinite(self.theta):
            raise ValueError("Rover heading must be finite")

        print("\n===== AUTONOMOUS NAVIGATION STARTED =====")

        # Reset mission diagnostics
        self.navigation_steps = 0
        self.normal_movements = 0
        self.recovery_movements = 0
        self.successful_movements = 0
        self.failed_movements = 0
        self.total_distance_travelled = 0.0
        self.minimum_obstacle_clearance = float("inf")
        self.mission_status = "RUNNING"
        self.initial_goal_distance = self.calculate_goal_distance(
            self.x,
            self.y,
            goal_x,
            goal_y
        )
        self.last_goal_x = goal_x
        self.last_goal_y = goal_y                

        step_count = 0
        stuck_count = 0
        max_stuck_steps = 2

        while step_count < max_steps:

            if self.emergency_stop:
                print("\nNAVIGATION ABORTED: Emergency stop active.")
                self.total_missions += 1
                self.failed_missions += 1
                self.mission_status = "FAILED" 
                self.record_mission()                               
                return False

            if self.has_reached_goal(
                goal_x,
                goal_y,
                tolerance
            ):
                print("\n===== MISSION COMPLETED =====")
                print("ROVER E9 reached its goal!")
                self.mission_status = "SUCCESS"   
                self.total_missions += 1
                self.completed_missions += 1
                self.record_mission()                
                
                return True

            print(f"\n===== NAVIGATION STEP {step_count + 1} =====")
            self.navigation_steps += 1

            remaining_distance = self.calculate_goal_distance(
                self.x,
                self.y,
                goal_x,
                goal_y
            )

            adaptive_distance = min(
                step_distance,
                remaining_distance
            )

            print(
                f"\nAdaptive movement distance: "
                f"{adaptive_distance:.2f} m"
            )

            candidate = self.plan_goal_directed_path(
                adaptive_distance,
                goal_x,
                goal_y
            )

            if candidate is None:

                print("\nNO SAFE GOAL-DIRECTED PATH FOUND.")
                print("Attempting autonomous recovery...")

                recovery_success = self.attempt_recovery(
                    distance=1.0,
                    goal_x=goal_x,
                    goal_y=goal_y
                )

                if not recovery_success:
                    self.failed_movements += 1
                    print("\nNAVIGATION FAILED: Recovery unsuccessful.")
                    self.total_missions += 1
                    self.failed_missions += 1                    
                    self.mission_status = "FAILED"
                    self.record_mission()                    
                    return False
                self.recovery_movements += 1
                self.successful_movements += 1

                new_distance = self.calculate_goal_distance(
                    self.x,
                    self.y,
                    goal_x,
                    goal_y
                )

                progress = remaining_distance - new_distance

                if progress >= 0.05:
                    stuck_count = 0
                    print(f"\nRecovery progress: {progress:.2f} m")
                else:
                    stuck_count += 1
                    print("\nWARNING: Recovery made insufficient progress.")
                    print("Consecutive stuck steps:", stuck_count)

                if stuck_count >= max_stuck_steps:
                    print("\nNAVIGATION FAILED: Rover is stuck.")
                    self.total_missions += 1
                    self.failed_missions += 1
                    self.mission_status = "FAILED"
                    self.record_mission()
                    return False

                step_count += 1
                continue

            success = self.execute_candidate_path(candidate)

            if not success:
                self.failed_movements += 1
                print("\nNAVIGATION FAILED: Movement execution failed.")
                self.total_missions += 1
                self.failed_missions += 1
                self.mission_status = "FAILED"
                self.record_mission()
                return False

            self.normal_movements += 1
            self.successful_movements += 1

            new_distance = self.calculate_goal_distance(
                self.x,
                self.y,
                goal_x,
                goal_y
            )

            progress = remaining_distance - new_distance

            if progress >= 0.05:
                stuck_count = 0
                print(f"\nGoal progress: {progress:.2f} m")
            else:
                stuck_count += 1
                print("\nWARNING: Insufficient goal progress.")
                print("Consecutive stuck steps:", stuck_count)

            if stuck_count >= max_stuck_steps:
                print("\nNAVIGATION FAILED: Rover is stuck.")
                self.total_missions += 1
                self.failed_missions += 1
                self.mission_status = "FAILED"
                self.record_mission()
                return False

            step_count += 1

        print("\nNAVIGATION STOPPED: Maximum steps reached.")

        self.total_missions += 1
        self.failed_missions += 1
        self.mission_status = "FAILED"

        self.record_mission()

        return False

    def record_mission(self):
        mission_record = {
            "mission_number": self.total_missions,
            "status": self.mission_status,
            "navigation_steps": self.navigation_steps,
            "normal_movements": self.normal_movements,
            "recovery_movements": self.recovery_movements,
            "successful_movements": self.successful_movements,
            "failed_movements": self.failed_movements,
            "distance_travelled": round(
                self.total_distance_travelled, 2
            ),
            "minimum_clearance": (
                round(self.minimum_obstacle_clearance, 2)
                if math.isfinite(self.minimum_obstacle_clearance)
                else 0.0
            )
        }

        self.mission_history.append(mission_record)

        if self.export_mission_history():
            print("\nMission record saved successfully.")
        else:
            print("\nWARNING: Mission record saved in memory only.")

    def validate_mission_record(self, mission):
        if not isinstance(mission, dict):
            print("INVALID RECORD: Mission data must be a dictionary.")
            return False        
        required_fields = [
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

        for field in required_fields:

            if field not in mission:
                print("INVALID RECORD: Missing field:", field)
                return False

        if not isinstance(mission["mission_number"], int) or isinstance(mission["mission_number"], bool) or mission["mission_number"] <= 0:
            print("INVALID RECORD: Mission number must be a positive integer.")
            return False

        if mission["status"] not in ["SUCCESS", "FAILED"]:
            print("INVALID RECORD: Unknown mission status.")
            return False

        integer_fields = [
            "navigation_steps",
            "normal_movements",
            "recovery_movements",
            "successful_movements",
            "failed_movements"
        ]

        for field in integer_fields:

            if not isinstance(mission[field], int) or isinstance(mission[field], bool) or mission[field] < 0:
                print("INVALID RECORD:", field, "must be a non-negative integer.")
                return False

        numeric_fields = [
            "distance_travelled",
            "minimum_clearance"
        ]

        for field in numeric_fields:

            if (
                not isinstance(mission[field], (int, float))
                or isinstance(mission[field], bool)
                or not math.isfinite(mission[field])
                or mission[field] < 0
            ):
                print("INVALID RECORD:", field, "must be a non-negative finite number.")
                return False


        if (
            mission["successful_movements"]
            != (
                mission["normal_movements"]
                + mission["recovery_movements"]
            )
        ):
            print("INVALID RECORD: Successful movement count is inconsistent.")
            return False
        return True

    def load_mission_history(self, filename="data/rover_mission_history.json"):
        if os.path.exists(filename):

            try:

                with open(filename, "r") as file:

                    loaded_history = json.load(file)

            except (OSError, json.JSONDecodeError) as error:

                print("\nMISSION HISTORY LOADING ERROR:")
                print(error)
                print("Unable to load mission history.")
                return

            self.mission_history = []

            if isinstance(loaded_history, list):

                for mission in loaded_history:

                    if self.validate_mission_record(mission):

                        self.mission_history.append(mission)

                    else:

                        print("Skipping invalid mission record.")

            else:

                print("INVALID HISTORY FILE: Expected a list of missions.")

            self.total_missions = max(
                (
                    mission["mission_number"]
                    for mission in self.mission_history
                ),
                default=0
            )

            self.completed_missions = sum(
                1 for mission in self.mission_history
                if mission["status"] == "SUCCESS"
            )

            self.failed_missions = sum(
                1 for mission in self.mission_history
                if mission["status"] == "FAILED"
            )

            print("\nPrevious mission history loaded.")
            print("Records loaded:", len(self.mission_history))

        else:

            print("\nNo previous mission history found. Starting fresh.")



    def export_mission_history(self, filename="data/rover_mission_history.json"):

        valid_history = []

        for mission in self.mission_history:

            if self.validate_mission_record(mission):
                valid_history.append(mission)

            else:
                print("INVALID RECORD: Excluded from export.")

        temporary_filename = f"{filename}.tmp"

        try:
            with open(temporary_filename, "w") as file:
                json.dump(
                    valid_history,
                    file,
                    indent=4
                )

            os.replace(temporary_filename, filename)

        except OSError as error:
            print("\nMISSION HISTORY EXPORT ERROR:")
            print(error)
            print("Mission history remains available in memory.")

            try:
                if os.path.exists(temporary_filename):
                    os.remove(temporary_filename)
            except OSError:
                print("WARNING: Temporary file cleanup failed.")

            return False

        print("\nMission history exported successfully.")
        print("Valid records exported:", len(valid_history))
        print("File:", filename)

        return True


    def print_mission_history(self):

        print("\n")
        print("=" * 50)
        print("          ROVER E9 MISSION HISTORY")
        print("=" * 50)

        if not self.mission_history:
            print("No mission records available.")
            return

        for mission in self.mission_history:

            print(f"\n--- MISSION {mission['mission_number']} ---")

            print("Status:", mission["status"])
            print("Navigation steps:", mission["navigation_steps"])
            print("Normal movements:", mission["normal_movements"])
            print("Recovery movements:", mission["recovery_movements"])
            print("Successful movements:", mission["successful_movements"])
            print("Failed movements:", mission["failed_movements"])

            print(
                "Distance travelled:",
                f"{mission['distance_travelled']:.2f} m"
            )

            print(
                "Minimum obstacle clearance:",
                f"{mission['minimum_clearance']:.2f} m"
            )

        print("=" * 50)

    def calculate_mission_history_statistics(self):

        total_recorded = sum(
            1 for mission in self.mission_history
            if self.validate_mission_record(mission)
        )

        successful = 0
        failed = 0
        total_distance = 0.0
        total_clearance = 0.0
        total_recoveries = 0
        total_successful_movements = 0
        total_failed_movements = 0
        total_movement_attempts = 0

        for mission in self.mission_history:

            if not self.validate_mission_record(mission):
                print("Skipping invalid mission record in statistics.")
                continue

            if mission["status"] == "SUCCESS":
                successful += 1

            elif mission["status"] == "FAILED":
                failed += 1

            total_distance += mission["distance_travelled"]
            total_clearance += mission["minimum_clearance"]
            total_recoveries += mission["recovery_movements"]

            total_successful_movements += mission["successful_movements"]
            total_failed_movements += mission["failed_movements"]

            total_movement_attempts += (
                mission["successful_movements"]
                + mission["failed_movements"]
            )

        if total_recorded > 0:
            completion_rate = (
                successful / total_recorded
            ) * 100
        else:
            completion_rate = 0.0

        if total_recorded > 0:
            average_distance = total_distance / total_recorded
        else:
            average_distance = 0.0
        if total_recorded > 0:
            average_clearance = total_clearance / total_recorded
        else:
            average_clearance = 0.0

        if total_successful_movements > 0:

            recovery_frequency = (
                total_recoveries / total_successful_movements
            ) * 100

        else:

            recovery_frequency = 0.0    


        if total_movement_attempts > 0:
            movement_efficiency = (
                total_successful_movements / total_movement_attempts
            ) * 100
        else:
            movement_efficiency = 0.0        

        statistics = {
            "total_recorded": total_recorded,
            "successful": successful,
            "failed": failed,
            "completion_rate": round(completion_rate, 2),
            "total_distance": round(total_distance, 2),
            "average_distance": round(average_distance, 2),
            "average_clearance": round(average_clearance, 2),
            "recovery_frequency": round(recovery_frequency, 2),
            "movement_efficiency": round(movement_efficiency, 2),
            "total_movement_attempts": total_movement_attempts,
            "total_successful_movements": total_successful_movements,
            "total_failed_movements": total_failed_movements                        
        }

        return statistics

    def print_navigation_report(self):

        print("\n")
        print("=" * 50)
        print("          ROVER E9 MISSION REPORT")
        print("=" * 50)

        print("\n--- MISSION STATUS ---")
        print("Mission outcome:", self.mission_status)

        print("\n--- NAVIGATION STATISTICS ---")
        print("Navigation steps:", self.navigation_steps)
        print("Normal movements:", self.normal_movements)
        print("Recovery movements:", self.recovery_movements)

        print("\n--- MOVEMENT RESULTS ---")
        print("Successful movements:", self.successful_movements)
        print("Failed movements:", self.failed_movements)
        total_movement_attempts = (
            self.successful_movements +
            self.failed_movements
        )

        if total_movement_attempts > 0:
            movement_success_rate = (
                self.successful_movements /
                total_movement_attempts
            ) * 100

            print(
                "Movement success rate:",
                f"{movement_success_rate:.2f}%"
            )
        else:
            print("Movement success rate: No attempts recorded.")

        print("\n--- DISTANCE ---")
        print(
            "Total distance travelled:",
            f"{self.total_distance_travelled:.2f} m"
        )
        if self.successful_movements > 0:
            average_distance = (
                self.total_distance_travelled /
                self.successful_movements
            )

            print(
                "Average distance per successful movement:",
                f"{average_distance:.2f} m"
            )
        else:
            print("Average distance: No successful movements.")

        print("\n--- OBSTACLE CLEARANCE ---")

        if self.minimum_obstacle_clearance == float("inf"):
            print("Minimum clearance: No measurements recorded.")
        else:
            print(
                "Minimum clearance:",
                f"{self.minimum_obstacle_clearance:.2f} m"
            )

        print("\n--- MISSION PERFORMANCE ---")
        print("Total missions:", self.total_missions)
        print("Completed missions:", self.completed_missions)
        print("Failed missions:", self.failed_missions)

        if self.total_missions > 0:
            completion_rate = (
                self.completed_missions / self.total_missions
            ) * 100

            print(
                "Mission completion rate:",
                f"{completion_rate:.2f}%"
            )
        else:
            print("Mission completion rate: No missions recorded.")
        if self.successful_movements > 0:
            recovery_frequency = (
                self.recovery_movements /
                self.successful_movements
            ) * 100

            print(
                "Recovery frequency:",
                f"{recovery_frequency:.2f}%"
            )
        else:
            print("Recovery frequency: No movements recorded.")

        if self.total_distance_travelled > 0:
            final_goal_distance = self.calculate_goal_distance(
                self.x,
                self.y,
                self.last_goal_x,
                self.last_goal_y
            )

            distance_reduced = (
                self.initial_goal_distance - final_goal_distance
            )

            movement_efficiency = (
                distance_reduced / self.total_distance_travelled
            ) * 100

            print(
                "Movement efficiency:",
                f"{movement_efficiency:.2f}%"
            )
        else:
            print("Movement efficiency: No movement recorded.")                    
        
        print("\n--- OVERALL PERFORMANCE EVALUATION ---")

        if self.mission_status == "SUCCESS":
            print("Mission evaluation: SUCCESSFUL")
        elif self.mission_status == "FAILED":
            print("Mission evaluation: UNSUCCESSFUL")
        else:
            print("Mission evaluation: INCOMPLETE")

        if self.total_missions > 0:
            if completion_rate >= 90:
                print("Reliability rating: EXCELLENT")
            elif completion_rate >= 70:
                print("Reliability rating: GOOD")
            elif completion_rate >= 50:
                print("Reliability rating: FAIR")
            else:
                print("Reliability rating: POOR")        
        print("=" * 50)

    def steer_to_heading(self, target_angle):
        if self.emergency_stop:
            print("Steering blocked! Emergency stop is active.")
            return False

        turn_angle = self.calculate_turn_angle(target_angle)

        print("\n===== STEERING CONTROLLER =====")
        print("Current heading:", self.theta)
        print("Target heading:", target_angle)
        print("Required rotation:", turn_angle)

        self.turn(turn_angle)

        print("New heading:", self.theta)

        return True

    def execute_candidate_path(self, candidate):
        if self.emergency_stop:
            print("Execution blocked! Emergency stop is active.")
            return False

        if candidate is None or not candidate["safe"]:
            print("Execution rejected: Invalid or unsafe candidate.")
            return False

        start_x = self.x
        start_y = self.y

        end_x = candidate["end_x"]
        end_y = candidate["end_y"]

        target_heading = math.degrees(
            math.atan2(
                end_y - start_y,
                end_x - start_x
            )
        ) % 360

        print("\n===== SAFE PATH EXECUTION =====")

        if not self.is_path_fully_safe(
            start_x, start_y,
            end_x, end_y
        ):
            print("Execution aborted: Safety check failed.")
            return False

        if not self.steer_to_heading(target_heading):
            return False

        distance = math.hypot(
            end_x - start_x,
            end_y - start_y
        )

        self.move_forward(distance)

        if math.hypot(
            self.x - end_x,
            self.y - end_y
        ) > 0.01:
            print("Execution incomplete: Destination not reached.")
            return False

        actual_distance = math.hypot(
            self.x - start_x,
            self.y - start_y
        )

        self.total_distance_travelled += actual_distance
        print("PATH EXECUTION SUCCESSFUL")
        print(f"Final position: ({self.x:.2f}, {self.y:.2f})")

        return True

    def plan_local_path(self, distance):
        print("\n===== ROVER E9 LOCAL PATH PLANNER =====")

        candidates = self.generate_candidate_paths(distance)

        best_candidate = self.select_best_candidate(candidates)

        if best_candidate is None:
            print("\nPLANNING FAILED: No safe candidate.")
            return None

        print("\nLOCAL PATH PLANNING SUCCESSFUL")

        return best_candidate

    def mark_obstacles(self, points):

        for point in points:

            x, y = point

            grid_x, grid_y = self.world_to_grid(x, y)

            if (
                0 <= grid_x < self.grid_width
                and 0 <= grid_y < self.grid_height
            ):

                self.occupancy_grid[grid_y, grid_x] = 1
                
                # Update probabilistic occupancy map
                self.update_cell_log_odds(grid_x, grid_y, True)

        print("\n===== OBSTACLES MARKED =====")

        occupied_cells = np.count_nonzero(
            self.occupancy_grid == 1
        )

        print("Occupied cells:", occupied_cells)

    def predict_position(self, distance):

        angle_rad = math.radians(self.theta)

        predicted_x = self.x + distance * math.cos(angle_rad)
        predicted_y = self.y + distance * math.sin(angle_rad)

        print("\n===== PREDICTED POSITION =====")
        print(f"Current X: {self.x:.2f} m")
        print(f"Current Y: {self.y:.2f} m")
        print(f"Predicted X: {predicted_x:.2f} m")
        print(f"Predicted Y: {predicted_y:.2f} m")
        print("==============================")

        return predicted_x, predicted_y

    def update_occupancy_map(self, resolution=2):
        # 1. Perform LiDAR scan
        scan = self.lidar_scan(resolution)

        # 2. Convert scan into point cloud
        points = self.lidar_point_cloud(scan)

        # 3. Mark detected obstacles
        self.mark_obstacles(points)

        # 4. Mark free space
        self.mark_free_space(scan)

        print("\n===== OCCUPANCY MAP UPDATED =====")
        print("Rover position:", self.x, self.y)
        print("Detected LiDAR points:", len(points))

    def plot_occupancy_grid(self):

        plt.figure(figsize=(8, 8))

        plt.imshow(
            self.occupancy_grid,
            origin="lower",
            extent=[
                0, self.map_size,
                0, self.map_size
            ],
            cmap="gray_r",
            vmin=-1,
            vmax=1
        )

        # Plot rover trajectory
        plt.plot(
            self.path_x,
            self.path_y,
            color="blue",
            linewidth=2,
            label="Rover trajectory"
        )

        # Mark starting position
        plt.scatter(
            self.path_x[0],
            self.path_y[0],
            color="green",
            s=80,
            label="Starting position"
        )

        # Mark current position
        plt.scatter(
            self.x,
            self.y,
            color="red",
            s=80,
            label="Current position"
        )

        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.title("Rover Occupancy Grid Map")
        plt.colorbar(label="Occupancy State")
        plt.legend()
        plt.grid(False)

        print("\n===== MAP STATISTICS =====")

        unknown_cells = np.count_nonzero(self.occupancy_grid == -1)
        free_cells = np.count_nonzero(self.occupancy_grid == 0)
        occupied_cells = np.count_nonzero(self.occupancy_grid == 1)

        print("Unknown cells:", unknown_cells)
        print("Free cells:", free_cells)
        print("Occupied cells:", occupied_cells)
        print("Total cells:", self.occupancy_grid.size)

        plt.show()

    def mark_free_space(self, scan):

        for angle, distance in scan.items():

            global_angle = self.theta + angle
            angle_rad = math.radians(global_angle)

            # Calculate the laser endpoint
            end_x = self.x + distance * math.cos(angle_rad)
            end_y = self.y + distance * math.sin(angle_rad)

            # Convert rover position to grid coordinates
            start_grid_x, start_grid_y = self.world_to_grid(
                self.x, self.y
            )

            # Convert laser endpoint to grid coordinates
            end_grid_x, end_grid_y = self.world_to_grid(
                end_x, end_y
            )

            # Find every grid cell crossed by the laser
            cells = self.supercover_line(
                start_grid_x, start_grid_y, end_grid_x, end_grid_y
            )

            # Mark cells as free, excluding the endpoint
            for grid_x, grid_y in cells[:-1]:

                if (
                    0 <= grid_x < self.grid_width
                    and 0 <= grid_y < self.grid_height
                ):

                    if self.occupancy_grid[grid_y, grid_x] != 1:

                        self.occupancy_grid[grid_y, grid_x] = 0

                        # Update probabilistic occupancy map
                        self.update_cell_log_odds(grid_x, grid_y, False)

        print("\n===== FREE SPACE MARKED =====")

        free_cells = np.count_nonzero(
            self.occupancy_grid == 0
        )

        print("Free cells:", free_cells)

    def check_predicted_collision(self, distance):

        predicted_x, predicted_y = self.predict_position(distance)

        print("\n===== PREDICTED COLLISION CHECK =====")

        for index, obstacle in enumerate(self.obstacles):

            obstacle_x, obstacle_y, obstacle_radius = obstacle

            center_distance = math.sqrt(
                (obstacle_x - predicted_x) ** 2 +
                (obstacle_y - predicted_y) ** 2
            )

            clearance = center_distance - obstacle_radius - self.radius

            if clearance <= 0:
                status = "COLLISION!"
            elif clearance <= 1.5:
                status = "WARNING!"
            else:
                status = "SAFE"

            print(
                f"Obstacle {index + 1}: "
                f"{clearance:.2f} m clearance | {status}"
            )

        print("====================================")   
   
    def check_path_collision(self, distance):

        steps = 30
        step_distance = distance / steps

        self.last_checked_path = []
        minimum_clearance = float("inf")

        angle_rad = math.radians(self.theta)

        print("\n===== PATH COLLISION CHECK =====")

        for step in range(steps + 1):

            current_x = self.x + step * step_distance * math.cos(angle_rad)
            current_y = self.y + step * step_distance * math.sin(angle_rad)

            self.last_checked_path.append((current_x, current_y))

            for index, obstacle in enumerate(self.obstacles):

                obstacle_x, obstacle_y, obstacle_radius = obstacle

                center_distance = math.sqrt(
                    (obstacle_x - current_x) ** 2 +
                    (obstacle_y - current_y) ** 2
                )

                clearance = center_distance - obstacle_radius - self.radius
                if clearance < minimum_clearance:
                    minimum_clearance = clearance

                if clearance <= 0:
                    print(
                        f"COLLISION at step {step}: "
                        f"Obstacle {index + 1} | "
                        f"Clearance: {clearance:.2f} m"
                    )

                elif clearance <= 1.5:
                    print(
                        f"WARNING at step {step}: "
                        f"Obstacle {index + 1} | "
                        f"Clearance: {clearance:.2f} m"
                    )
        if minimum_clearance < self.minimum_obstacle_clearance:
            self.minimum_obstacle_clearance = minimum_clearance
        print(f"Minimum clearance: {minimum_clearance:.2f} m")

        if minimum_clearance <= 0:
            print("PATH STATUS: BLOCKED")

        elif minimum_clearance < 0.5:
            print("PATH STATUS: UNSAFE")

        else:
            print("PATH STATUS: SAFE")

        print("Path inspection complete.")
        print("===============================")
        return minimum_clearance
    
    def evaluate_directions(self, distance):

        candidate_angles = [0, 30, -30, 60, -60, 90, -90]

        print("\n===== DIRECTION EVALUATION =====")

        results = {}
        for angle in candidate_angles:

            original_theta = self.theta

            self.theta = (original_theta + angle) % 360

            print(f"\nTesting direction: {angle} degrees")

            minimum_clearance = self.check_path_collision(distance)

            self.candidate_paths[angle] = self.last_checked_path.copy()

            results[angle] = minimum_clearance

            self.theta = original_theta

        
        print("\n===== CANDIDATE SUMMARY =====")

        for angle, clearance in results.items():
            print(f"Direction {angle} degrees: {clearance:.4f} m clearance")
        print("\nDirection evaluation complete.")
        print("================================")

        safe_directions = {
            angle: clearance
            for angle, clearance in results.items()
            if clearance >= 0.5
        }

        if safe_directions:

            best_direction = max(
                safe_directions,
                key=safe_directions.get
            )

            self.selected_direction = best_direction

            print("\n===== AUTONOMOUS DECISION =====")
            print(f"Selected direction: {best_direction} degrees")
            print(
                f"Expected clearance: "
                f"{safe_directions[best_direction]:.2f} m"
            )

            print("\nExecuting selected direction...")

            self.turn(best_direction)

            print("Direction executed.")

            print("\nMoving forward...")
            self.move_forward(distance)

            self.display_status()

            print("\nChecking new position...")

            self.detect_obstacles()

        else:
            self.emergency_stop = True

            print("\nNO SAFE DIRECTION FOUND!")
            print("EMERGENCY STOP ACTIVATED!")


    def safe_move(self, distance):

        print("\n===== SAFE MOVEMENT REQUEST =====")

        self.move_forward(distance)

        print("=================================")
    
    def reset_emergency_stop(self):

        self.emergency_stop = False

        print("Emergency stop RESET.")
        print("Rover movement is now enabled.")

    def move_forward(self, distance):
        if self.emergency_stop:
            print("Movement blocked! Emergency stop is active.")
            return
        
        minimum_clearance = self.check_path_collision(distance)

        if minimum_clearance < 0.5:
            print("MOVEMENT BLOCKED: Unsafe path!")
            return

        angle_rad = math.radians(self.theta)

        self.x += distance * math.cos(angle_rad)
        self.y += distance * math.sin(angle_rad)

        self.path_x.append(self.x)
        self.path_y.append(self.y)
        self.path_theta.append(self.theta)

    def turn(self, angle):

        self.theta += angle
        self.theta = self.theta % 360

    def drive(self, speed, duration):

        if self.emergency_stop:
            print("Drive command blocked! Emergency stop is active.")
            return

        distance = speed * duration
        self.move_forward(distance)

    def rotate(self, angular_velocity, duration):

        angle_change = angular_velocity * duration

        self.turn(angle_change)

    def move_and_rotate(self, speed, angular_velocity, duration):

        if self.emergency_stop:
            print("Movement and rotation blocked! Emergency stop is active.")
            return

        dt = 0.01
        steps = int(duration / dt)

        for _ in range(steps):

            angle_rad = math.radians(self.theta)

            next_x = self.x + speed * math.cos(angle_rad) * dt
            next_y = self.y + speed * math.sin(angle_rad) * dt

            # Check the next position before moving
            if not self.check_position_safety(next_x, next_y):

                print("\nOBSTACLE DETECTED DURING CURVED MOVEMENT!")
                print("Evaluating alternative directions...")

                self.evaluate_directions(1.0)

                return

            # Commit movement only if safe
            self.x = next_x
            self.y = next_y

            self.theta += angular_velocity * dt
            self.theta %= 360

            # Record the new state
            self.path_x.append(self.x)
            self.path_y.append(self.y)
            self.path_theta.append(self.theta)


    def simulate_motion(self, speed, angular_velocity, duration, dt):
        if self.emergency_stop:
            print("Simulation blocked! Emergency stop is active.")
            return
        steps = int(duration / dt)

        for _ in range(steps):

            angle_rad = math.radians(self.theta)

            self.x += speed * math.cos(angle_rad) * dt
            self.y += speed * math.sin(angle_rad) * dt

            self.theta += angular_velocity * dt
            self.theta = self.theta % 360

            # Record each position
            self.path_x.append(self.x)
            self.path_y.append(self.y)
            self.path_theta.append(self.theta)

    def detect_obstacles(self):

        print("\n===== OBSTACLE DETECTION =====")

        for index, obstacle in enumerate(self.obstacles):

            obstacle_x, obstacle_y, obstacle_radius = obstacle

            distance = math.sqrt(
                (obstacle_x - self.x) ** 2 +
                (obstacle_y - self.y) ** 2
            )
            surface_distance = distance - obstacle_radius - self.radius
            if surface_distance <= 0:
                status = "COLLISION!"
                self.emergency_stop = True

            elif surface_distance <= 1.5:
                status = "WARNING - TOO CLOSE!"
                self.emergency_stop = True

            else:
                status = "SAFE"
            print(
                f"Obstacle {index + 1}: "
                f"{surface_distance:.2f} m from surface | {status}"
            )
           
        if self.emergency_stop:
            print("EMERGENCY STOP ACTIVATED!")
        print("==============================")

    def display_status(self):

        print("===== ROVER STATUS =====")
        print(f"X Position: {self.x:.2f} m")
        print(f"Y Position: {self.y:.2f} m")
        print(f"Orientation: {self.theta:.2f} degrees")
        print("========================")

    def plot_trajectory(self):

        plt.figure(figsize=(9, 7))

        plt.plot(
            self.path_x,
            self.path_y,
            label="Rover trajectory",
            linewidth=2
        )

        # Draw candidate paths
        for angle, points in self.candidate_paths.items():

            path_x = [point[0] for point in points]
            path_y = [point[1] for point in points]

            if angle == self.selected_direction:
                color = "green"
                label = f"Selected candidate ({angle}°)"
            else:
                color = "red"
                label = f"Rejected candidate ({angle}°)"

            plt.plot(
                path_x,
                path_y,
                linestyle="--",
                color=color,
                label=label,
                alpha=0.7
            )

        common_length = min(
            len(self.path_x),
            len(self.path_y),
            len(self.path_theta)
        )

        step = max(1, common_length // 10)

        x_positions = self.path_x[:common_length:step]
        y_positions = self.path_y[:common_length:step]
        angles = self.path_theta[:common_length:step]

        heading_x = [
            math.cos(math.radians(angle))
            for angle in angles
        ]

        heading_y = [
            math.sin(math.radians(angle))
            for angle in angles
        ]

        plt.quiver(
            x_positions,
            y_positions,
            heading_x,
            heading_y,
            angles="xy",
            scale_units="xy",
            scale=2.5,
            color="purple",
            label="Rover heading"
        )

        plt.scatter(
            self.path_x[0],
            self.path_y[0],
            color="green",
            label="Start",
            s=80
        )

        plt.scatter(
            self.path_x[-1],
            self.path_y[-1],
            color="red",
            label="Finish",
            s=80
        )
        rover_circle = Circle(
            (self.x, self.y),
            self.radius,
            color="blue",
            alpha=0.25,
            label="Rover footprint"
        )

        plt.gca().add_patch(rover_circle)

        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")

        plt.title("Rover Trajectory")

        plt.legend()
        plt.grid(True)
        plt.axis("equal")

        angle_rad = math.radians(self.theta)

        plt.arrow(
            self.x,
            self.y,
            0.6 * math.cos(angle_rad),
            0.6 * math.sin(angle_rad),
            head_width=0.15,
            head_length=0.2,
            color="red",
            label="Rover heading"
        )

        for index, obstacle in enumerate(self.obstacles):

            obstacle_x, obstacle_y, obstacle_radius = obstacle

            obstacle_circle = Circle(
                (obstacle_x, obstacle_y),
                obstacle_radius,
                color="black",
                alpha=0.5,
                label="Obstacles" if index == 0 else ""
            )

            plt.gca().add_patch(obstacle_circle)

        plt.show()

    def add_obstacle(self, x, y, radius):

        obstacle = (x, y, radius)

        self.obstacles.append(obstacle)

        print(
            f"Obstacle added: "
            f"X={x}, Y={y}, Radius={radius}"
        )
    
    def remove_obstacle(self, index):

        if 0 <= index < len(self.obstacles):

            removed = self.obstacles.pop(index)

            print(f"Obstacle removed: {removed}")

        else:

            print("Invalid obstacle index!")


    def display_environment(self):

        print("\n===== ENVIRONMENT MAP =====")

        print(f"Total obstacles: {len(self.obstacles)}")

        for index, obstacle in enumerate(self.obstacles):

            x, y, radius = obstacle

            print(
                f"Obstacle {index}: "
                f"X={x}, Y={y}, Radius={radius} m"
            )

        print("===========================")

    def move_obstacle(self, index, new_x, new_y):

        if 0 <= index < len(self.obstacles):

            old_obstacle = self.obstacles[index]

            obstacle_radius = old_obstacle[2]

            self.obstacles[index] = (
                new_x,
                new_y,
                obstacle_radius
            )

            print(
                f"Obstacle {index} moved to "
                f"X={new_x}, Y={new_y}"
            )

        else:
            print("Invalid obstacle index!")

    def check_position_safety(self, x, y):

        for index, obstacle in enumerate(self.obstacles):

            obstacle_x, obstacle_y, obstacle_radius = obstacle

            distance = math.sqrt(
                (obstacle_x - x) ** 2 +
                (obstacle_y - y) ** 2
            )

            clearance = distance - obstacle_radius - self.radius

            if clearance < 0.5:

                print(
                    f"CURVED PATH BLOCKED! "
                    f"Obstacle {index + 1}, "
                    f"Clearance: {clearance:.2f} m"
                )

                return False

        return True


# =========================
# =========================
