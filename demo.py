import sys
sys.path.append('core')

import argparse
import os
import cv2
import glob
import numpy as np
import torch
from PIL import Image

from raft import RAFT
from utils import flow_viz
from utils.utils import InputPadder



DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)


def viz(img, flo, save_path=None):
    img = img[0].permute(1,2,0).cpu().numpy()
    flo = flo[0].permute(1,2,0).cpu().numpy()
    
    # map flow to rgb image
    flo = flow_viz.flow_to_image(flo)
    img_flo = np.concatenate([img, flo], axis=0)

    # 将BGR转换为RGB并归一化
    img_flo_rgb = img_flo[:, :, [2,1,0]]/255.0
    
    # 保存图像而不是显示
    if save_path is not None:
        cv2.imwrite(save_path, (img_flo_rgb * 255).astype(np.uint8))
        print(f'光流结果已保存到: {save_path}')
    else:
        # 尝试显示（如果没有图形界面会失败）
        try:
            cv2.imshow('image', img_flo_rgb)
            cv2.waitKey()
        except Exception as e:
            print(f'无法显示图像（可能没有图形界面）: {e}')
            print('提示：使用 --output 参数指定输出目录来保存结果图像')


def demo(args):
    model = torch.nn.DataParallel(RAFT(args))
    # 自动检测设备并加载模型
    map_location = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.load_state_dict(torch.load(args.model, map_location=map_location))

    model = model.module
    model.to(DEVICE)
    model.eval()

    # 创建输出目录
    output_dir = args.output if hasattr(args, 'output') and args.output else None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        images = glob.glob(os.path.join(args.path, '*.png')) + \
                 glob.glob(os.path.join(args.path, '*.jpg'))
        
        images = sorted(images)
        for idx, (imfile1, imfile2) in enumerate(zip(images[:-1], images[1:])):
            print(f'处理图像对 {idx+1}/{len(images)-1}: {os.path.basename(imfile1)} -> {os.path.basename(imfile2)}')
            
            image1 = load_image(imfile1)
            image2 = load_image(imfile2)

            padder = InputPadder(image1.shape)
            image1, image2 = padder.pad(image1, image2)

            flow_low, flow_up = model(image1, image2, iters=20, test_mode=True)
            
            # 保存或显示结果
            if output_dir:
                save_path = os.path.join(output_dir, f'flow_{idx:04d}.png')
                viz(image1, flow_up, save_path=save_path)
            else:
                viz(image1, flow_up)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help="restore checkpoint")
    parser.add_argument('--path', help="dataset for evaluation")
    parser.add_argument('--output', help="output directory to save flow visualizations")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')
    args = parser.parse_args()

    demo(args)
