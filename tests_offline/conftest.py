"""Offline tests: run with  python3 -m pytest tests_offline  (no ROS needed).

The fake ROS layer in fake_ros.py lets the real node code run on any PC.
On the robot, use colcon build / colcon test instead.
"""
import os
import sys

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src', 'auv_vision', 'test'))   # scene_builder

import fake_ros  # noqa: E402

fake_ros.install()

for path in ('src/auv_guidance', 'src/auv_mission_planner', 'src/auv_vision'):
    sys.path.insert(0, os.path.join(ROOT, path))
