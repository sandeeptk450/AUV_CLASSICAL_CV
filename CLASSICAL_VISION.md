# Classical computer vision (no YOLO)

This repository is a copy of Pranav's `niot_auv` (commit `61108e2`, "new
jetson-pi bridge added") with one big change: **object detection runs on
classical OpenCV instead of YOLO**. No neural network, no model file, no
training data, no GPU and no inference server are needed.

Everything else (mission planner, guidance, control, Pi daemon, simulator)
is Pranav's code as it was. The detector publishes the same topics and
class names that YOLO did, so the rest of the stack works without changes.

![Detector output on drawn test scenes](docs/classical_vision_demo.jpg)

*The picture shows drawn test scenes, not real pool footage. Regenerate it
with `python3 docs/make_demo_image.py`.*

## Why classical CV

* It runs on the Jetson Nano's CPU. It takes about 10 ms per 640x480 frame
  on an ordinary PC CPU; the Nano is several times slower, so measure it
  there with `classical_vision_offline` (it prints frames per second).
* No labelled dataset or training is needed.
* When it fails, you can see why: open the mask in `hsv_tuner` and move a
  slider.
* The cost: it depends on colour. It must be tuned for the real pool and
  lighting, and it is easier to fool than a well trained YOLO model.

## How each object is found

Every frame is shrunk to 640 px wide, blurred and turned into HSV. For each
object a colour mask is made, then the blobs in the mask must also pass a
**shape test**, because colour alone is not enough (a red buoy and a red
torpedo board share a colour).

| Object | Colour (pool default) | Shape test | Published as |
|---|---|---|---|
| Buoy | red, yellow, green | round (circularity, fills its circle), solid (no ring), vivid colour (not a face or hand) | `red_buoy`, `yellow_buoy`, `green_buoy`, plus `buoy` for the target colour |
| Gate | orange | two vertical posts of similar height side by side, **or** one hollow frame (posts + top bar) | `gate` |
| Path | orange | one long solid strip; its angle is measured | `orange_path` |
| Torpedo board | red | big, roughly rectangular, not round, vivid red (not maroon cloth or brick), and its cut-out must be visible (`require_hole`) | `torpedo_target` |
| Bin | white + red X/O | Pranav's bin finder (`bin_detection.py`), then the X/O must be vivid red (not skin) and a sensible size, and the white area must be under half the frame | `bin` (wanted marker), `bin_other_marker` (wrong marker) |

Order matters: the bin is found first so its red X/O is not taken for a buoy
or torpedo board; the gate is found before the path so the gate posts are not
reported as a path.

A small tracker only publishes an object after it was seen in 3 of the last
4 frames (about 0.2 s), and smooths the centre, size and range. If an object
"jumps" more than a quarter of the image diagonal from where it was last
seen, it counts as a new object and needs 3 frames again, so two different
false blobs taking turns can never be published.

## Only the current task's object is detected

During a task the node runs only the detector that task needs. For example,
during the bin-drop task it looks only for bins: buoys, the gate, the path
and the torpedo board are not detected or published, even if they are in
view. This also saves CPU on the Jetson Nano.

* **BT mission planner (auv_full):** automatic. The planner publishes the
  current objective's `target_class` on `/vision/active_targets` (`buoy`,
  `gate`, `bin`, `torpedo_target`) and `all` when no mission is running.
* **Mission sequencer:** automatic too; its `/vision/mode` strings
  (`buoy_full`, `path_and_gate_scan`, `dropper_full`, ...) are understood.
* **By hand** (testing one object):

  ```bash
  ros2 topic pub --once /vision/active_targets std_msgs/String "{data: bin}"
  ros2 topic pub --once /vision/active_targets std_msgs/String "{data: 'buoy,gate'}"
  ros2 topic pub --once /vision/active_targets std_msgs/String "{data: all}"
  ros2 run auv_vision classical_vision --ros-args -p active_targets:=bin
  ```

Words accepted: `buoy`, `gate`, `path`, `torpedo`, `bin`, their class names
(`torpedo_target`, `orange_path`), `dropper`, `all` and `none`. The debug image
shows what is being detected ("detecting: bin"). When only the path is wanted,
gate detection still runs in the background (not published) so the gate
posts are not mistaken for the path.

## What is published

| Topic | Type | Used by |
|---|---|---|
| `/vision/targets` | `auv_interfaces/TargetDetectionArray` | BT mission planner, guidance server |
| `/vision/debug_image` | `sensor_msgs/Image` | you (rqt_image_view) |
| `/vision/path_angle` | `std_msgs/Float32`, radians, + = path turns left | path following |
| `/vision/detections` | `std_msgs/String` (JSON, same format as `object_detector`) | buoy task tree |
| `/vision/<marker/gate/bin/target/torpedo>_found` | `std_msgs/Bool` | mission sequencer |
| `/vision/marker_pose` | `geometry_msgs/Vector3` (norm_x, norm_y, path angle) | path tree |
| `/vision/<gate/bin/target/torpedo>_pose` | `std_msgs/Float32MultiArray` (norm_x, norm_y, range) | task nodes |

The last four rows are the old `object_detector` topics; turn them off with
`-p publish_legacy_topics:=false`.

In each `TargetDetection`:

* `center_u_px`, `center_v_px`, `err_u_px`, `err_v_px` are in the camera's
  real pixels (`err = centre - image middle`).
* `area_px` is the bounding-box area (width x height), the same meaning YOLO
  had, so the guidance gains and desired areas still fit.
* `relative_offset_body.x` is the estimated range in metres (from the known
  real size and `fx_px`), `y`/`z` the sideways/up offsets, using the same
  convention as `object_detector`. All zero when the size is unknown.

The node listens to `/mission/target_buoy_color` (the mission sequencer
already publishes it) and `/vision/bin_marker` (`X` or `O`) to change the
target at run time.

## Running it

The launch files start the classical detector by default:

```bash
ros2 launch auv_mission_planner auv_full.launch.py
ros2 launch auv_mission_planner auv_full.launch.py target_buoy_color:=yellow bin_marker:=O
ros2 launch auv_mission_planner auv_full.launch.py vision_config:=/path/to/my_tuned.yaml
ros2 launch auv_mission_planner auv_full.launch.py vision_backend:=yolo yolo_model_path:=best.pt
```

`auv_base`, `auv_task_test` and `auv_bin_drop_test` take the same
`vision_backend`, `target_buoy_color` and `bin_marker` arguments.

On its own:

```bash
ros2 run auv_vision camera_publisher
ros2 run auv_vision classical_vision
ros2 run rqt_image_view rqt_image_view /vision/debug_image
```

With the Gazebo world (`competition_course.sdf`), use the simulator
colours:

```bash
ros2 run auv_vision classical_vision --ros-args \
  -p config_file:=$(ros2 pkg prefix auv_vision)/share/auv_vision/config/classical_vision_sim.yaml \
  -p image_topic:=/competition/front/image
```

Node parameters: `config_file`, `image_topic`, `target_buoy_color`,
`target_marker`, `publish_debug_image`, `publish_legacy_topics`,
`max_rate_hz` (0 = every frame; lower it if the Nano falls behind).

## Tuning in the pool (do this before any mission)

All colours and shape limits are in
`src/auv_vision/config/classical_vision.yaml`, with comments. The colours
there are starting values. Under water, red turns dark and brownish and
yellow drifts towards green, so they **must** be tuned on real footage.

1. Record the camera in the pool with each object in view at a few
   distances, for example `ros2 bag record /camera/image_raw`, or simply
   save a video from the USB camera.
2. Open it in the tuner (needs a screen):

   ```bash
   ros2 run auv_vision hsv_tuner pool_run.mp4 --config src/auv_vision/config/classical_vision.yaml
   ```

   Left: the frame with the detections. Right: the mask of the selected
   colour range. **Click on the object in the left picture** to set the
   range around its colour, then move the sliders until only the object is
   white. `n` / `p`
   change the range (buoy red, buoy yellow, gate, ...), space pauses, `.`
   steps one frame, `s` saves to `classical_vision.tuned.yaml`.
3. Copy the values you like into `classical_vision.yaml` (or pass the tuned
   file with `vision_config:=`), then `colcon build --packages-select auv_vision`.
4. Check the whole recording:

   ```bash
   ros2 run auv_vision classical_vision_offline pool_run.mp4 --config my_tuned.yaml --out results/
   ```

   It prints how often each object was found, and writes `results/annotated.mp4`
   and `results/detections.csv`. Add `--save-raw-every 15` to also keep every
   15th camera frame unmarked in `results/raw/`, for tuning later.

Things to set for the real course:

* **Gate colour.** The default is orange, the same as the path. Set it to the
  real gate colour. When gate and path share a colour, only a pair of posts
  or a full frame counts as a gate; one post alone is not a gate.
* **Real sizes** (`real_diameter_m`, `real_width_m`) and `fx_px`, if you
  want the range estimates to be right. The gate width is 0 (unknown) by
  default.
* **Bins.** A white area only counts as a bin when a vivid red X or O is
  found on it (`bin.require_marker: true`, the default). Without this,
  people in light clothes, walls and lights were taken for bins. If bins are
  needed from far away before the marker can be read, set it to `false`.
* **Orange path / gate.** Only vivid orange counts (`S lo 150`, average
  saturation of the blob at least `min_mean_saturation: 170`), and a path blob
  bigger than 40% of the frame is ignored. This stops wooden tables, skin and
  cardboard being taken for a path or gate. If the real tape looks duller under
  water, lower these with `hsv_tuner`.
* `preprocess.white_balance` can help when red looks grey under water. It
  changes every hue, so re-tune all ranges with it on.

## Problems fixed in the old vision code

These were in `niot_auv` and are fixed here:

1. **Bin detector crash.** `detect_bins()` returned `(None, None)` on frames
   with almost no white or grey pixels, and `estimate_bin_detection()` then
   failed with `TypeError: cannot unpack non-iterable NoneType object`.
   `bin_detection_node` only catches cv_bridge/OpenCV errors, so this error
   escapes its callback. It now returns an empty list.
2. **Old `classical_vision_node`: one orange blob was published as both
   `gate` and `path`**, and the path was called `path` while the simulator
   and the newer code use `orange_path`.
3. **Old node sent fixed areas** (bin 20000, torpedo 16000 px). Guidance
   drives forward from `desired_area - area`; with the torpedo's fixed 16000
   equal to its desired 16000, the AUV would never move towards the board.
   The real box area is sent now.
4. **Old torpedo detector boxed every red pixel in the frame**, so a red buoy
   anywhere in view became part of (or the whole of) the "torpedo target".
5. **Colour overlap.** Buoy red (H 0-12) overlapped orange (H 5-22), so an
   orange path or gate could be published as a buoy and a red buoy as a
   gate/path. Ranges no longer overlap, and shape tests separate objects that
   share a colour.
6. Errors were hidden by `except Exception: pass`; they are now logged.

The other problems listed in the niot_auv bug reports (thruster command
path, yaw sign, Pi daemon restart, and so on) are **not** changed here; this
repository only replaces the vision. AUV_FIX holds those fixes.

## Tests

Without ROS (uses small stand-ins for rclpy and the messages):

```bash
python3 -m pytest tests_offline src/auv_vision/test/test_classical_detectors.py \
  src/auv_vision/test/test_classical_tools.py src/auv_vision/test/test_bin_detection.py \
  src/auv_vision/test/test_torpedo_detection.py
```

On the Jetson with ROS 2 Jazzy:

```bash
colcon build --symlink-install
colcon test --packages-select auv_vision && colcon test-result --verbose
```

The tests draw fake scenes (`src/auv_vision/test/scene_builder.py`) and check
each detector, the confusing cases (red X/O vs buoy, highlight vs cut-out,
posts vs path), the 3-of-4 tracker and its jump check, the YAML files, the ROS node, and that
the guidance server, BT planner and buoy task tree accept the output. They
also check that the launch files start the classical detector by default.
They do not replace testing on real pool video.

## Files

| File | What it is |
|---|---|
| `src/auv_vision/auv_vision/classical_detectors.py` | all detectors, the tracker and the debug drawing (no ROS) |
| `src/auv_vision/auv_vision/classical_config.py` | default settings, YAML loading and checks |
| `src/auv_vision/auv_vision/classical_vision_node.py` | the ROS 2 node (rewritten) |
| `src/auv_vision/auv_vision/hsv_tuner.py` | slider tool for the colour ranges |
| `src/auv_vision/auv_vision/classical_vision_offline.py` | runs the detector on videos/images without ROS |
| `src/auv_vision/auv_vision/frame_source.py` | reads camera / video / images for the two tools |
| `src/auv_vision/config/classical_vision.yaml` | pool settings (used by default) |
| `src/auv_vision/config/classical_vision_sim.yaml` | Gazebo world colours |
| `src/auv_mission_planner/launch/*.launch.py` | `vision_backend` argument, classical by default |
| `tests_offline/`, `src/auv_vision/test/test_classical_*.py` | tests |
