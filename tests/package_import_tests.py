import os
import sys
import torch

# Add the project root to the Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

print("torch.__version__", torch.__version__)

import mmpose.apis
print("mmpose.apis imported successfully")
print("Available functions:", dir(mmpose.apis))

from mmpose.apis import init_model, inference, visualization
print("mmpose.apis functions imported successfully")


# Use absolute paths based on project root
config_file = os.path.join(project_root, 'models', 'config_files', 'hrnet_w32_coco_256x192.py')
checkpoint_file = os.path.join(project_root, 'models', 'weights', 'hrnet_w32_coco_256x192-c78dce93_20200708.pth')

# Verify files exist
if not os.path.exists(config_file):
    print(f"Config file not found: {config_file}")
    sys.exit(1)

if not os.path.exists(checkpoint_file):
    print(f"Checkpoint file not found: {checkpoint_file}")
    sys.exit(1)

print(f"Config file: {config_file}")
print(f"Checkpoint file: {checkpoint_file}")

try:
    model = init_model(config_file, checkpoint_file, device='cpu')
    print("Model initialized successfully")
except Exception as e:
    print(f"Error initializing model: {e}")
    sys.exit(1)

# Example usage (commented out as in original)
# img_path = os.path.join(project_root, 'input', 'sample_image.jpg')
# 
# if os.path.exists(img_path):
#     # Run inference
#     pose_results = inference(model, img_path)
# 
#     # Visualize results (this returns a PIL Image)
#     vis_img = visualization(model, img_path, pose_results)
# 
#     # Save or display
#     output_path = os.path.join(project_root, 'output', 'pose_result.jpg')
#     vis_img.save(output_path)
#     print(f"Results saved to: {output_path}")
# else:
#     print(f"Sample image not found: {img_path}")

print("All imports and model initialization completed successfully!")
