import torch
model_path = 'scam_shield_model.pth'
data = torch.load(model_path, map_location=torch.device('cpu'))
keys = list(data.keys())
print(f"Total keys: {len(keys)}")
for key in keys:
    print(key)
