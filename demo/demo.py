import sys
import os
import io
import os.path as osp
import argparse
import numpy as np
import cv2
import shutil
import torch
import tarfile
import zipfile
import tempfile
import torchvision.transforms as transforms
import torch.backends.cudnn as cudnn
import pickle
import types
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.extend([str(ROOT/'main'), str(ROOT/'data'), str(ROOT/'common')])

from config import cfg
from model import get_pose_net
from dataset import generate_patch_image
from utils.pose_utils import process_bbox, pixel2cam
from utils.vis import vis_keypoints, vis_3d_multiple_skeleton

def parse_args():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--gpu', type=str, dest='gpu_ids')
    parser.add_argument('--model_type', type=str, dest='model_type', choices=['XS','S','M','L'],
                        help='Model variant: XS (Atto 2UP), S (Femto-L 2UP), M (Femto-L 3UP), L (Femto-L 3UP)')
    parser.add_argument('--upsample3', action='store_true', 
                        help='Force 3 upsampling blocks (8->16->32->64). Default uses paper config per model type.')
    args = parser.parse_args()

    assert args.model_type, 'Model type is required.'
    return args


# argument parsing
device = 'cuda' if torch.cuda.is_available() else 'cpu'
args = parse_args()
# cfg.set_args(args.gpu_ids)
cudnn.benchmark = True if device == 'cuda' else False

# ConvNeXt joint set
joint_num = 18
joints_name = ('Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 
                   'R_Hip', 'R_Knee', 'R_Ankle', 'Torso', 
                   'Neck', 'Head', 'R_Shoulder', 'R_Elbow', 
                   'R_Wrist', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 
                   'Thorax', 'Nose')
flip_pairs = ( (2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13)
              , (17, 18), (19, 20) 
             )
skeleton = ( (10, 9), (9, 8), (8, 11), (8, 14),
            (11, 12), (12, 13), (14, 15), (15, 16),
            (11, 4), (14, 1), (0, 4), (0, 1),
            (4, 5), (5, 6), (1, 2), (2, 3)
           )

# --- helper: set model hyperparams per model type to match checkpoints/paper ---
def set_model_hparams_from_model_type(cfg, model_type: str, force_upsample3: bool = False):
    # Paper-documented mapping
    table = {
        'XS': {
            'backbone_cfg': ([2,2,6,2], [40,80,160,320]),
            'depth': 128,
            'depth_dim': 32,
            'deconv3_upsample': False,  # keep output at 32x32 (256/8)
        },
        'S': {
            'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
            'depth': 256,
            'depth_dim': 32,
            'deconv3_upsample': False,
        },
        'M': {
            'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
            'depth': 256,
            'depth_dim': 64,
            'deconv3_upsample': False,
        },
        'L': {
            'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
            'depth': 512,
            'depth_dim': 64,
            'deconv3_upsample': False,
        },
    }
    spec = table[model_type]
    cfg.backbone_cfg = spec['backbone_cfg']
    cfg.depth = spec['depth']
    cfg.depth_dim = spec['depth_dim']
    
    # Override with --upsample3 flag if specified
    use_upsample3 = force_upsample3 if force_upsample3 else spec['deconv3_upsample']
    setattr(cfg, 'deconv3_upsample', use_upsample3)
    
    if force_upsample3 and not spec['deconv3_upsample']:
        print(f">>> Using 3UP (8->16->32->64) instead of default 2UP for {model_type}")
        # Adjust output_shape to 64x64 when using 3UP
        cfg.output_shape = (cfg.input_shape[0]//4, cfg.input_shape[1]//4)
    else:
        # Default: keep output_shape at input/8 (32x32 for 256x256 input)
        cfg.output_shape = (cfg.input_shape[0]//8, cfg.input_shape[1]//8)

# snapshot load
model_path = f'ConvNeXtPose_{args.model_type}.tar'

# robust checkpoint loading (handle DataParallel 'module.' prefix and mismatches)
def load_checkpoint_flex(model, ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device)
    sd = state['network'] if isinstance(state, dict) and 'network' in state else state

    model_sd = model.state_dict()
    ckpt_keys = list(sd.keys())
    has_module = any(k.startswith('module.') for k in ckpt_keys)
    model_has_module = any(k.startswith('module.') for k in model_sd.keys())

    # normalize prefix
    if has_module and not model_has_module:
        sd = {k[7:]: v for k,v in sd.items() if k.startswith('module.')}
    elif not has_module and model_has_module:
        sd = {f'module.{k}': v for k,v in sd.items()}
    
    # Remap head layer names: checkpoint uses Sequential indices (0,1,2...) 
    # but model uses named attributes (dwconv, norm, pwconv, act, upsample1)
    # Mapping: 0->dwconv, 1->norm, 2->pwconv (act and upsample1 have no params)
    remapped_sd = {}
    layer_name_map = {'0': 'dwconv', '1': 'norm', '2': 'pwconv'}
    
    for k, v in sd.items():
        new_key = k
        # Match patterns like head.deconv_layers_N.INDEX.param
        if k.startswith('head.deconv_layers_'):
            parts = k.split('.')
            if len(parts) >= 4 and parts[2] in layer_name_map:
                # Replace index with named layer
                parts[2] = layer_name_map[parts[2]]
                new_key = '.'.join(parts)
        remapped_sd[new_key] = v
    
    sd = remapped_sd

    # filter incompatible shapes
    filtered = {}
    skipped = []
    for k,v in sd.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append((k, v.shape, model_sd.get(k).shape if k in model_sd else 'KEY_NOT_IN_MODEL'))

    missing = [k for k in model_sd.keys() if k not in filtered]
    
    if skipped:
        print(f"\n>>> Skipping {len(skipped)} incompatible keys (prefix/shape):")
        for key, ckpt_shape, model_shape in skipped:
            print(f"    {key}")
            print(f"      checkpoint: {ckpt_shape}, model: {model_shape}")
    
    if missing:
        print(f"\n>>> Model missing {len(missing)} keys (will remain randomly init):")
        for key in missing:
            print(f"    {key} : {model_sd[key].shape}")

    model.load_state_dict(filtered, strict=False)

model = get_pose_net(cfg, False, joint_num)
model = model.to(device)
load_checkpoint_flex(model, model_path, device)
model.eval()
# image transform
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
    mean=cfg.pixel_mean, std=cfg.pixel_std)])
img_path = 'input.jpg'
original_img = cv2.imread(img_path)
original_img_height, original_img_width = original_img.shape[:2]

# prepare bbox
bbox_list = [
    [139.41, 102.25, 222.39, 241.57],
    [287.17, 61.52, 74.88, 165.61],
    [540.04, 48.81, 99.96, 223.36],
    [372.58, 170.84, 266.63, 217.19],
    [0.5, 43.74, 90.1, 220.09]]  # xmin, ymin, width, height
# obtain this from RootNet (https://github.com/mks0601/3DMPPE_ROOTNET_RELEASE/tree/master/demo)
root_depth_list = [11250.5732421875, 15522.8701171875,
                   11831.3828125, 8852.556640625, 12572.5966796875]
assert len(bbox_list) == len(root_depth_list)
person_num = len(bbox_list)

# normalized camera intrinsics
focal = [1500, 1500]  # x-axis, y-axis
princpt = [original_img_width/2, original_img_height/2]  # x-axis, y-axis
print('focal length: (' + str(focal[0]) + ', ' + str(focal[1]) + ')')
print('principal points: (' + str(princpt[0]) + ', ' + str(princpt[1]) + ')')

# for each cropped and resized human image, forward it to PoseNet
output_pose_2d_list = []
output_pose_3d_list = []
for n in range(person_num):
    bbox = process_bbox(
        np.array(bbox_list[n]), original_img_width, original_img_height)
    img, img2bb_trans = generate_patch_image(
        original_img, bbox, False, 1.0, 0.0, False)
    img = transform(img).unsqueeze(0).to(device)

    # forward
    with torch.no_grad():
        pose_3d = model(img)  # x,y: pixel, z: root-relative depth (mm)

    # inverse affine transform (restore the crop and resize)
    pose_3d = pose_3d[0].cpu().numpy()
    pose_3d[:, 0] = pose_3d[:, 0] / cfg.output_shape[1] * cfg.input_shape[1]
    pose_3d[:, 1] = pose_3d[:, 1] / cfg.output_shape[0] * cfg.input_shape[0]
    pose_3d_xy1 = np.concatenate(
        (pose_3d[:, :2], np.ones_like(pose_3d[:, :1])), 1)
    img2bb_trans_001 = np.concatenate(
        (img2bb_trans, np.array([0, 0, 1]).reshape(1, 3)))
    pose_3d[:, :2] = np.dot(np.linalg.inv(
        img2bb_trans_001), pose_3d_xy1.transpose(1, 0)).transpose(1, 0)[:, :2]
    output_pose_2d_list.append(pose_3d[:, :2].copy())

    # root-relative discretized depth -> absolute continuous depth
    pose_3d[:, 2] = (pose_3d[:, 2] / cfg.depth_dim * 2 - 1) * \
        (cfg.bbox_3d_shape[0]/2) + root_depth_list[n]
    pose_3d = pixel2cam(pose_3d, focal, princpt)
    output_pose_3d_list.append(pose_3d.copy())

# visualize 2d poses
vis_img = original_img.copy()
for n in range(person_num):
    vis_kps = np.zeros((3, joint_num))
    vis_kps[0, :] = output_pose_2d_list[n][:, 0]
    vis_kps[1, :] = output_pose_2d_list[n][:, 1]
    vis_kps[2, :] = 1
    vis_img = vis_keypoints(vis_img, vis_kps, skeleton)

cv2.imwrite('output_pose_2d.jpg', vis_img)

# visualize 3d poses
vis_kps = np.array(output_pose_3d_list)
vis_3d_multiple_skeleton(vis_kps, np.ones_like(
    vis_kps), skeleton, 'output_pose_3d (x,y,z: camera-centered. mm.)')
