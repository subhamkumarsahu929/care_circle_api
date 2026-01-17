import torch
import os

model_path = 'scam_shield_model.pth'

if not os.path.exists(model_path):
    print(f"Error: {model_path} not found.")
    exit(1)

print(f"Inspecting {model_path}...")

try:
    # Try loading with weights_only=False to see if it's a full model object
    data = torch.load(model_path, map_location=torch.device('cpu'))
    
    print("\nFile Type:", type(data))
    
    if isinstance(data, dict):
        print("\nKeys in state dict (first 20):")
        keys = list(data.keys())
        for key in keys[:20]:
            print(f" - {key}")
        
        if len(keys) > 20:
            print(f" ... ({len(keys) - 20} more keys)")
            
        # Check for specific transformer architecture keys
        if any('bert' in k.lower() for k in keys):
            print("\nDetected BERT-like architecture keys!")
        if any('distilbert' in k.lower() for k in keys):
            print("\nDetected DistilBERT-like architecture keys!")
            
    else:
        print("\nLoaded object is not a dict. It might be a full model object.")
        print("Class:", data.__class__)
        if hasattr(data, 'state_dict'):
            print("Model has state_dict. Keys (first 10):", list(data.state_dict().keys())[:10])

except Exception as e:
    print(f"Error loading model: {e}")
