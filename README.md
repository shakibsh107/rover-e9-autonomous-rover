This README describes implemented capabilities separately from planned development, which is important for technical credibility.

# ROVER E9 — Autonomous Rover Simulator

ROVER E9 is a Python-based autonomous mobile robotics simulation project.

The project focuses on developing and testing robotics software concepts,
including rover kinematics, LiDAR simulation, occupancy-grid mapping,
obstacle avoidance, autonomous navigation, and mission management.

## Current Capabilities

- Rover movement and steering
- Obstacle detection and collision checking
- Simulated LiDAR scanning
- Point-cloud generation
- Occupancy-grid mapping
- Probabilistic mapping using log odds
- Rover footprint safety checking
- Local path planning
- Goal-directed autonomous navigation
- Autonomous recovery
- Emergency-stop system
- Mission history and statistics
- Persistent JSON mission records
- Reliability and regression testing

## Project Structure

- `rover.py` — Core rover simulator
- `tests/` — Test suite
- `config/` — Configuration files
- `data/` — Mission history and simulation data
- `docs/` — Technical documentation

## Requirements

- Python 3
- NumPy
- Matplotlib

## Run the Simulator

Activate the virtual environment:

```bash
source .venv/bin/activate
```
