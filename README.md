# Point-to-Voxel SLAM

This repository contains the code for the paper  
**Implicit Point-to-Voxel LiDAR-IMU SLAM** (currently under double-blind review).



## Open-Source Plan
This anonymous only include the draft P2V-SLAM codes (but not the final version).  

This repo now includes many test codes which will be removed later. 

We'll make a clean and elegant release after the paper is accepted.   
Due to our limited time, now the installation and configure is not tested on different platforms, which means the reviewers may have troubles when compiling the code. Sorry for that.  

Due to double-blind review constraints, we are currently unable to upload the full dataset through an anonymous channel.  
So datasets and training codes for training the `VE-Net` and `IR-Net` is not released. Now only a pre-trained model is provided (in "models")

We have released and will release the following components:
- The **complete SLAM system** (this repository)
- The pretrained model (see "model" file)
- **Network training code and training data** (not yet released)



## Dependencies
- libtorch  
- onnxruntime  
- Other required dependencies

## Running the System

### Configuration
Please modify the following files before running:
- Update the configuration paths for **libtorch** and **onnxruntime** in `CMakeLists.txt`
- Modify the model file path in `config/mid360_ours.yaml`

### Launch
```bash
roslaunch p2v p2v_ours.launch
```

