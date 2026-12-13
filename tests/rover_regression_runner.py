import json
import math

from rover import Rover


print("\n===== LESSON 23.13: AUTONOMOUS NAVIGATION TEST =====")

obstacles = [
    (5.0, 2.0, 0.5),
    (8.0, 5.0, 0.7)
]

rover = Rover(
    x=2.0,
    y=2.0,
    obstacles=obstacles
)

rover.create_occupancy_grid()

rover.occupancy_grid.fill(0)
rover.log_odds_grid.fill(-5.0)

success = rover.navigate_to_goal(
    goal_x=12.0,
    goal_y=2.0,
    step_distance=1.0,
    tolerance=0.3,
    max_steps=20
)

rover.print_navigation_report()
print("\n===== FINAL MISSION REPORT =====")
print("Mission successful:", success)
print("Final position:", (round(rover.x, 2), round(rover.y, 2)))
print(
    "Distance to goal:",
    round(
        rover.calculate_goal_distance(
            rover.x,
            rover.y,
            12.0,
            2.0
        ),
        2
    ),
    "m"
)
print("\n===== LESSON 23.14: DIAGNOSTIC RESET TEST =====")

second_success = rover.navigate_to_goal(
    goal_x=13.0,
    goal_y=2.03,
    step_distance=1.0,
    tolerance=0.3,
    max_steps=5
)

rover.print_navigation_report()

print("\nSecond mission successful:", second_success)
print("\n===== LESSON 23.16: THIRD MISSION TEST =====")

third_success = rover.navigate_to_goal(
    goal_x=14.0,
    goal_y=2.03,
    step_distance=1.0,
    tolerance=0.3,
    max_steps=5
)

rover.print_navigation_report()

print("\nThird mission successful:", third_success)

print("\n===== LESSON 23.16: MISSION HISTORY TEST =====")

rover.print_mission_history()

print("\n===== LESSON 23.17: JSON EXPORT TEST =====")

rover.export_mission_history()

print("\n===== MISSION HISTORY STATISTICS =====")

history_statistics = rover.calculate_mission_history_statistics()

print("Total recorded missions:", history_statistics["total_recorded"])
print("Successful missions:", history_statistics["successful"])
print("Failed missions:", history_statistics["failed"])
print("Historical completion rate:", f'{history_statistics["completion_rate"]:.2f}%')
print("Total distance across all missions:", f'{history_statistics["total_distance"]:.2f} m')
print(
    "Average distance per mission:",
    f'{history_statistics["average_distance"]:.2f} m'
)
print(
    "Average minimum obstacle clearance:",
    f'{history_statistics["average_clearance"]:.2f} m'
)

print(
    "Historical recovery frequency:",
    f'{history_statistics["recovery_frequency"]:.2f}%'
)
print(
    "Historical movement efficiency:",
    f'{history_statistics["movement_efficiency"]:.2f}%'
)
print(
    "Total historical movement attempts:",
    history_statistics["total_movement_attempts"]
)
print(
    "Total historical successful movements:",
    history_statistics["total_successful_movements"]
)
print(
    "Total historical failed movements:",
    history_statistics["total_failed_movements"]
)
print(
    "Movement totals consistent:",
    history_statistics["total_movement_attempts"] ==
    (
        history_statistics["total_successful_movements"]
        + history_statistics["total_failed_movements"]
    )
)

print("\n===== LESSON 23.19: VALIDATION TEST =====")

test_mission = {
    "mission_number": 100,
    "status": "SUCCESS",
    "navigation_steps": 12,
    "normal_movements": 12,
    "recovery_movements": 0,
    "successful_movements": 12,
    "failed_movements": 0,
    "distance_travelled": 11.33,
    "minimum_clearance": 0.6
}

validation_result = rover.validate_mission_record(test_mission)

print("Valid mission accepted:", validation_result)

print("\n===== INVALID MISSION TEST =====")

invalid_mission = {
    "mission_number": -5,
    "status": "SUCCESS",
    "navigation_steps": 12,
    "normal_movements": 12,
    "recovery_movements": 0,
    "successful_movements": 12,
    "failed_movements": 0,
    "distance_travelled": 11.33,
    "minimum_clearance": 0.6
}

invalid_result = rover.validate_mission_record(invalid_mission)

print("Invalid mission accepted:", invalid_result)
print("\n===== CORRUPTED RECORD TEST =====")

corrupted_mission = "CORRUPTED MISSION DATA"

corrupted_result = rover.validate_mission_record(corrupted_mission)

print("Corrupted mission accepted:", corrupted_result)

print("\n===== CORRUPTED HISTORY LOADING TEST =====")

rover.load_mission_history("rover_test_corrupt.json")

print("Accepted records:", len(rover.mission_history))
print("Restored mission counter:", rover.total_missions)

print("\n===== BROKEN JSON FILE TEST =====")

rover.load_mission_history("rover_broken.json")

print("Program continued after loading error.")
print("\n===== HISTORY PRESERVATION TEST =====")

print("Records still in memory:", len(rover.mission_history))
print("Mission counter:", rover.total_missions)

print("\n===== EXPORT VALIDATION TEST =====")

rover.mission_history.append({
    "mission_number": -10,
    "status": "SUCCESS"
})

rover.export_mission_history("data/rover_validation_test.json")
print("\n===== LESSON 24.1: EMERGENCY STOP TEST =====")

previous_stop_state = rover.emergency_stop

rover.emergency_stop = True

rover.move_forward(1.0)

print("Emergency stop active:", rover.emergency_stop)

rover.emergency_stop = previous_stop_state
print("\n===== LESSON 24.2: POSITION SAFETY TEST =====")

initial_x = rover.x
initial_y = rover.y

rover.emergency_stop = True

rover.move_forward(2.0)

print("Initial position:", (initial_x, initial_y))
print("Final position:", (rover.x, rover.y))

print(
    "Position unchanged:",
    rover.x == initial_x and rover.y == initial_y
)

rover.emergency_stop = False
print("\n===== LESSON 24.3: HEADING SAFETY TEST =====")

initial_heading = rover.theta

rover.emergency_stop = True

rover.steer_to_heading(90.0)

print("Initial heading:", initial_heading)
print("Final heading:", rover.theta)

print(
    "Heading unchanged:",
    rover.theta == initial_heading
)

rover.emergency_stop = False
print("\n===== LESSON 24.4: EMERGENCY STOP STATE TEST =====")

rover.emergency_stop = True
print("Emergency stop activated:", rover.emergency_stop)

rover.emergency_stop = False
print("Emergency stop deactivated:", rover.emergency_stop)

print(
    "Emergency stop state restored:",
    rover.emergency_stop is False
)
print("\n===== LESSON 24.5: MOVEMENT RESUMPTION TEST =====")

rover.emergency_stop = True

blocked_x = rover.x
blocked_y = rover.y

rover.move_forward(1.0)

print(
    "Position unchanged during emergency stop:",
    rover.x == blocked_x and rover.y == blocked_y
)

rover.emergency_stop = False

rover.move_forward(1.0)

print("Emergency stop released:", not rover.emergency_stop)
print(
    "Movement resumed:",
    math.hypot(rover.x - blocked_x, rover.y - blocked_y) > 0
)
print("\n===== LESSON 24.6: AUTONOMOUS EMERGENCY STOP TEST =====")

rover.emergency_stop = True

navigation_result = rover.navigate_to_goal(
    goal_x=18.0,
    goal_y=2.0
)

print("Navigation result:", navigation_result)
print("Mission status:", rover.mission_status)
print("Failed mission counter:", rover.failed_missions)
print("Emergency stop still active:", rover.emergency_stop)

rover.emergency_stop = False

print("\n===== LESSON 24.7: FAILED MISSION RECOVERY TEST =====")

recovered_rover = Rover(
    x=2.0,
    y=2.0
)

print("Recovered mission records:", len(recovered_rover.mission_history))
print("Recovered total missions:", recovered_rover.total_missions)
print("Recovered failed missions:", recovered_rover.failed_missions)
print("Recovered completed missions:", recovered_rover.completed_missions)
print("\n===== LESSON 24.8: MISSION HISTORY CONSISTENCY TEST =====")

successful_records = sum(
    1 for mission in recovered_rover.mission_history
    if mission["status"] == "SUCCESS"
)

failed_records = sum(
    1 for mission in recovered_rover.mission_history
    if mission["status"] == "FAILED"
)

print("Successful records:", successful_records)
print("Failed records:", failed_records)

print(
    "Success counter consistent:",
    successful_records == recovered_rover.completed_missions
)

print(
    "Failure counter consistent:",
    failed_records == recovered_rover.failed_missions
)

print(
    "Total counter consistent:",
    len(recovered_rover.mission_history) == recovered_rover.total_missions
)
print("\n===== LESSON 24.9: MISSION NUMBER INTEGRITY TEST =====")

mission_numbers = [
    mission["mission_number"]
    for mission in recovered_rover.mission_history
]

unique_numbers = set(mission_numbers)

print("Total mission numbers:", len(mission_numbers))
print("Unique mission numbers:", len(unique_numbers))

print(
    "No duplicate mission numbers:",
    len(mission_numbers) == len(unique_numbers)
)

print(
    "Sequential mission numbering:",
    sorted(mission_numbers) == list(
        range(1, len(mission_numbers) + 1)
    )
)
print("\n===== LESSON 24.10: MISSION RECORD STRUCTURE TEST =====")

valid_records = sum(
    1 for mission in recovered_rover.mission_history
    if recovered_rover.validate_mission_record(mission)
)

invalid_records = (
    len(recovered_rover.mission_history) - valid_records
)

print("Total records:", len(recovered_rover.mission_history))
print("Valid records:", valid_records)
print("Invalid records:", invalid_records)

print(
    "All records structurally valid:",
    invalid_records == 0
)
print("\n===== LESSON 24.11: MISSION STATUS DISTRIBUTION TEST =====")

status_counts = {}

for mission in recovered_rover.mission_history:
    status = mission["status"]

    status_counts[status] = status_counts.get(status, 0) + 1

print("Mission status distribution:", status_counts)

print(
    "Status totals consistent:",
    sum(status_counts.values()) == len(recovered_rover.mission_history)
)

print(
    "Successful count consistent:",
    status_counts.get("SUCCESS", 0) == recovered_rover.completed_missions
)

print(
    "Failed count consistent:",
    status_counts.get("FAILED", 0) == recovered_rover.failed_missions
)
print("\n===== LESSON 24.12: MISSION HISTORY ORDERING TEST =====")

mission_numbers = [
    mission["mission_number"]
    for mission in recovered_rover.mission_history
]

print("First mission number:", mission_numbers[0])
print("Last mission number:", mission_numbers[-1])

print(
    "History stored in chronological order:",
    mission_numbers == sorted(mission_numbers)
)
print("\n===== LESSON 24.13: MISSION DISTANCE VALIDATION TEST =====")

distances = [
    mission["distance_travelled"]
    for mission in recovered_rover.mission_history
]

invalid_distances = sum(
    1 for distance in distances
    if not isinstance(distance, (int, float))
    or isinstance(distance, bool)
    or not math.isfinite(distance)
    or distance < 0
)

total_historical_distance = sum(distances)

print("Recorded missions:", len(distances))
print("Invalid distance records:", invalid_distances)
print(
    "Total historical distance:",
    round(total_historical_distance, 2),
    "m"
)

print(
    "All distances valid:",
    invalid_distances == 0
)
print("\n===== LESSON 24.14: MINIMUM CLEARANCE VALIDATION TEST =====")

clearances = [
    mission["minimum_clearance"]
    for mission in recovered_rover.mission_history
]

invalid_clearances = sum(
    1 for clearance in clearances
    if not isinstance(clearance, (int, float))
    or isinstance(clearance, bool)
    or not math.isfinite(clearance)
    or clearance < 0
)

print("Recorded missions:", len(clearances))
print("Invalid clearance records:", invalid_clearances)

print(
    "All clearance values valid:",
    invalid_clearances == 0
)
print("\n===== LESSON 24.15: HISTORICAL PERFORMANCE SUMMARY =====")

historical_statistics = (
    recovered_rover.calculate_mission_history_statistics()
)

for metric, value in historical_statistics.items():
    print(f"{metric}: {value}")

print("\n===== PERFORMANCE SUMMARY TEST COMPLETE =====")
print("\n===== LESSON 24.16: HISTORICAL STATISTICS CONSISTENCY TEST =====")

independent_successful = sum(
    1 for mission in recovered_rover.mission_history
    if mission["status"] == "SUCCESS"
)

independent_failed = sum(
    1 for mission in recovered_rover.mission_history
    if mission["status"] == "FAILED"
)

independent_distance = sum(
    mission["distance_travelled"]
    for mission in recovered_rover.mission_history
)

independent_completion_rate = (
    independent_successful /
    len(recovered_rover.mission_history)
) * 100

print(
    "Completion rate consistent:",
    round(independent_completion_rate, 2)
    == historical_statistics["completion_rate"]
)

print(
    "Total distance consistent:",
    round(independent_distance, 2)
    == historical_statistics["total_distance"]
)

print(
    "Successful count consistent:",
    independent_successful == historical_statistics["successful"]
)

print(
    "Failed count consistent:",
    independent_failed == historical_statistics["failed"]
)

print("\n===== LESSON 24.17: MISSION HISTORY EXPORT VERIFICATION =====")

export_success = recovered_rover.export_mission_history(
    "data/rover_phase24_export_test.json"
)

print("Export method result:", export_success)

with open("data/rover_phase24_export_test.json", "r") as file:
    exported_records = json.load(file)

print("Exported records:", len(exported_records))

print(
    "Export record count consistent:",
    len(exported_records) == len(recovered_rover.mission_history)
)

print(
    "Exported JSON is a list:",
    isinstance(exported_records, list)
)
print("\n===== LESSON 24.18: EXPORTED DATA INTEGRITY TEST =====")

export_matches = (
    exported_records == recovered_rover.mission_history
)

print("Exported records:", len(exported_records))
print("Original records:", len(recovered_rover.mission_history))

print(
    "Exported data matches original:",
    export_matches
)
print("\n===== LESSON 24.19: EXPORT AND RELOAD ROUND-TRIP TEST =====")

round_trip_rover = Rover(x=2.0, y=2.0)

round_trip_rover.mission_history = []

with open("data/rover_phase24_export_test.json", "r") as file:
    round_trip_rover.mission_history = json.load(file)

print(
    "Original record count:",
    len(recovered_rover.mission_history)
)

print(
    "Reloaded record count:",
    len(round_trip_rover.mission_history)
)

print(
    "Round-trip data integrity:",
    round_trip_rover.mission_history
    == recovered_rover.mission_history
)
print("\n===== LESSON 24.20: PHASE 24 RELIABILITY ACCEPTANCE TEST =====")

records = recovered_rover.mission_history
statistics = recovered_rover.calculate_mission_history_statistics()

checks = {
    "Mission history is not empty": len(records) > 0,

    "All records are valid": all(
        recovered_rover.validate_mission_record(mission)
        for mission in records
    ),

    "Mission numbers are sequential": [
        mission["mission_number"] for mission in records
    ] == list(range(1, len(records) + 1)),

    "Lifetime mission counter is consistent":
        recovered_rover.total_missions == len(records),

    "Successful mission counter is consistent":
        recovered_rover.completed_missions == statistics["successful"],

    "Failed mission counter is consistent":
        recovered_rover.failed_missions == statistics["failed"],

    "Historical mission totals are consistent":
        statistics["successful"] + statistics["failed"]
        == statistics["total_recorded"],

    "All exported records match original":
        exported_records == recovered_rover.mission_history
}

for check, result in checks.items():
    print(f"{check}: {result}")

print(
    "\nPHASE 24 ACCEPTANCE:",
    "PASSED" if all(checks.values()) else "FAILED"
)