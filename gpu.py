import torch
from ultralytics import YOLO

# Check if CUDA is available
print("CUDA Available?", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU 😢")
