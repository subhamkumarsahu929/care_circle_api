import torch
model_path = 'scam_shield_model.pth'
data = torch.load(model_path, map_location=torch.device('cpu'))

for key in ['out_scam.weight', 'out_type.weight', 'out_flags.weight']:
    if key in data:
        print(f"Shape of {key}: {data[key].shape}")
