```bash
RADFormer

Introduction

**This project is currently under review  
The subsequent code will be released upon acceptance.**

**Environment Setting
conda create -n RADFormer python=3.8
conda activate RADFormer
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 -f https://download.pytorch.org/whl/cu111/torch_stable.html
pip install mmcv-full==1.6.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.10.0/index.html
pip install flash-attn==0.2.2 --no-build-isolation
pip install mmdet==2.28.2
pip install mmsegmentation==0.30.0
cd mmdetection3d
pip install -v -e .
cd ..
pip install ipython
pip install fvcore
pip install spconv-cu111==2.1.21
pip install yapf==0.40.0
pip install setuptools==59.5.0
pip install ccimport==0.3.7
pip install pccm==0.3.4
pip install timm

**Data Preparation
python tools/create_data_nusc.py --root-path ./data/nuscenes --out-dir ./data --extra-tag nuscenes_radar --version v1.0
**Folder structure
RADFormer
├── projects/
├── mmdetection3d/
├── tools/
├── ckpts/
├── data/
│   ├── nuscenes/
│   │   ├── maps/
│   │   ├── samples/
│   │   ├── sweeps/
│   │   ├── v1.0-test/
|   |   ├── v1.0-trainval/
|   ├── nuscenes_radar_temporal_infos_train.pkl
|   ├── nuscenes_radar_temporal_infos_val.pkl
|   ├── nuscenes_radar_temporal_infos_test.pkl

## Train & Inference
Train
```
bash tools/dist_train.sh projects/configs/RADFormer/rcdetr_90e_256×704_swinT1.py 8 --work-dir work_dirs/xxx/
```
Evaluation
```
bash tools/dist_test.sh projects/configs/RADFormer/rcdetr_90e_256×704_swinT1.py ckpts/xxx.pth 8 --eval bbox
```
Tracking
```
# following the scripts of CenterPoint.
```
Speed
```
python tools/benchmark.py projects/configs/test_speed/rcdetr_90e_256×704.py --checkpoint ckpts/xxx.pth
```
Visualize
```
python tools/visualize.py
```
We provide the trained model weights of RADFormer for evaluation and reproduction of our experimental results.

| Model | Backbone | Dataset | Download | Extraction Code |
|-------|----------|---------|----------|-----------------|
| RADFormer | Swin-T | nuScenes | [Baidu Netdisk] | swintAA.pth
Link: https://pan.baidu.com/s/17LgqazJimfp9gu6ZRCtAqg?pwd=yvft
Extraction code: yvft


**Acknowledgements
We thank these great works and open-source codebases: MMDetection3d, BEVFormer, DETR3D, PETR, StreamPETR, CMT, CenterPoint, FUTR3D.
'''
mAP: 0.569
mATE: 0.524
mASE: 0.258
mAOE: 0.363
mAVE: 0.197
mAAE：0.179
NDS: 0.626
'''

