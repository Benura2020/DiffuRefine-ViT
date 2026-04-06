import sys
sys.path.append("/Users/dilinarandika/Desktop/Main/FYP---IR-SDE/image-restoration-sde-main/codes/config/deraining")

import torch
from models.modules.ViT_NAFNet_arch import ConditionalViTNAFNet

device = torch.device('mps')
model = ConditionalViTNAFNet(
    img_channel=3, width=32, middle_blk_num=2, 
    enc_blk_nums=[1, 1, 1, 14], dec_blk_nums=[1, 1, 1, 1]
).to(device)

inp = torch.randn(2, 3, 96, 96).to(device)
cond = torch.randn(2, 3, 96, 96).to(device)
time = torch.tensor([50.0, 50.0]).to(device)

print("Starting forward pass...")
out = model(inp, cond, time)
print("Forward pass successful! Output shape:", out.shape)
