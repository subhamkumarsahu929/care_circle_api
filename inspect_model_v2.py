import torch
model_path = 'scam_shield_model.pth'
data = torch.load(model_path, map_location=torch.device('cpu'))
keys = list(data.keys())
print("\nTargeting classification keys:")
for key in keys:
    if 'classifier' in key.lower() or 'fc' in key.lower() or 'linear' in key.lower():
        print(f" - {key}")
