# Point-to-Voxel SLAM

This repository contains the code for the paper  
**Implicit Point-to-Voxel LiDAR-IMU SLAM** (currently under double-blind review).

## Open-Source Plan
We plan to release the following components:
- The **complete SLAM system** (this repository is already public)
- **Network training code and training data** (not yet released)

Due to double-blind review constraints, we are currently unable to upload the full dataset through an anonymous channel.  
All remaining code and data will be released after the paper is accepted.

## Dependencies
- libtorch  
- onnxruntime  
- Other required dependencies

## Running the System

### Configuration
Please modify the following files before running:
- Update the configuration paths for **libtorch** and **onnxruntime** in `CMakeLists.txt`
- Set the model file path in `config/mid360_ours.yaml`

### Launch
```bash
roslaunch p2v p2v_ours.launch
```