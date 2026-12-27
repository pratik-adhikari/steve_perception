# STEVE Perception

Unified 3D Perception & Scene Graph Pipeline.

---

## 1. Installation

### Repository
```bash
git clone --recursive git@gitlab.igg.uni-bonn.de:hrl_software/steve-moma/steve_perception.git
cd steve_perception
```

### Docker Setup
Required for full pipeline (Mapping + AI).
```bash
# Pull images and build custom services
docker compose pull
docker compose build
```

### Native Setup (Alternative)
Requirements: ROS 2 Humble, `rtabmap_ros`, `open3d`, `scipy`.
```bash
sudo apt install ros-humble-rtabmap-ros ros-humble-rtabmap-msgs ros-humble-navigation2
pip3 install open3d scipy
```

---

## 2. Mapping & Export

### Step 1: RTAB-Map
**Using Docker:**
```bash
docker compose up -d mapping
docker compose exec mapping ros2 launch steve_perception mapping.launch.py
```

**Using Native ROS 2:**
```bash
ros2 launch steve_perception mapping.launch.py
```
*Saves to `data/rtabmap.db` on exit.*

**Configuration:**
- `config/mapping.yaml`: Topics & Logging.
- `config/rtabmap_*.ini`: RTAB-Map Parameters.
- `source/configs/rtabmap_export.yaml`: export voxel size.

### Step 2: Export Data
```bash
# Export .db to .ply and images
python3 source/scripts/export_data.py data/rtabmap.db --output_dir data/pipeline_output
```

---

## 3. Perception Pipeline (AI)

Run these steps using the Docker services.

### Step 1: Segmentation (Mask3D)
> **Not runnable on this branch:** the Mask3D / OpenMask3D code and `run_segmentation.py` were removed on
> 2026-10-13. This step and Option B below only describe the old pipeline.

```bash
# Start Service
docker compose up -d mask3d

# Execute Segmentation
docker compose exec mask3d python3 source/scripts/run_segmentation.py --data data/pipeline_output --model mask3d
```

### Step 2: Detection & Fusion
**Option A: YOLO-Drawer**
```bash
docker compose up -d yolodrawer
python3 source/scripts/run_yolodrawer.py --data data/pipeline_output
```

**Option B: OpenMask3D**
```bash
docker compose up -d openmask
python3 source/scripts/run_openmask_client.py --data data/pipeline_output
```

### Step 3: Scene Graph Generation
```bash
python3 source/scripts/combine_inferences.py --data data/pipeline_output --output combined_output
python3 source/scripts/build_scene_graph.py --input data/pipeline_output/combined_output --output data/pipeline_output/generated_graph
```

---

## 4. Grasp detection

* **VGN** (`steve_perception/vgn/`): TSDF from depth views → 6-DOF grasps, used by
  `steve_wbc` ([README](steve_perception/vgn/README.md), `vgn_env` setup).
* **Grounded SAM target detector** (`gsam_target_detector`): finds the target from a text prompt or a taught
  object and publishes its centre for `steve_wbc`. It and Contact-GraspNet run as model servers in their own
  conda envs ([README](steve_perception/model_server/README.md)).
* **Hand-held grasp test** (`steve_perception/grasp_test/`): a USB RealSense (D415 / D435i) in
  your hand plays the wrist camera; snapshot → VGN or Contact-GraspNet (DiNBV-Grasp's server
  protocol) → grasp in the robot's `odom` → 9-DOF WBC trajectory, live in RViz
  ([README](steve_perception/grasp_test/README.md)):

```bash
ros2 launch steve_perception grasp_test_rviz.launch.py
ros2 run steve_perception handheld_grasp_test --live
```

---

## Documentation
- [**Pipeline Details**](docs/PIPELINE_USAGE.md)
- [**Technical Architecture**](docs/TECHNICAL_DETAILS.md)

---

## Contributors & Acknowledgments

This project is developed at the **Humanoid Robots Lab (HRL)**, University of Bonn.

- **Pratik Adhikari** - [GitHub](https://github.com/pratik-adhikari) | [Email](mailto:pratikadhikari.de@gmail.com)
- **Shrikar Nakhye** - [GitHub](https://github.com/Itsshriks) | [Email](mailto:nakhyeshrikar@icloud.com)

### Acknowledgements
- **Rohit Menon** - For mentorship and technical guidance on Neobotix platforms.
- **Prof. Maren Bennewitz** - Head of the Humanoid Robots Lab, University of Bonn.
