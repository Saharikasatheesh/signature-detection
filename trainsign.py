if __name__ == '__main__':
    import torch
    from ultralytics import YOLO

    # 🔍 Check if CUDA is available
    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else 'cpu'

    print("CUDA Available?", use_cuda)
    if use_cuda:
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        print("Using CPU 😢 (But hey, you're still training like a champ!)")

    # 🧠 Load base YOLO model (start fresh!)
    model = YOLO('yolov8n.pt')  # You can switch to yolov8s.pt or yolov8m.pt for more power

    # 📁 Your combined dataset YAML file
    dataset = 'data1.yaml'  # Make sure this has correct train/val paths and label name(s)

    # 🚀 Train the model from scratch
    model.train(
        data=dataset,
        epochs=100,         # Total training epochs
        imgsz=640,          # Image size
        batch=16,           # Batch size (adjust based on GPU VRAM)
        device=device,
        augment=True,       # Enable basic data augmentation
        degrees=3,
        translate=0.05,
        scale=0.3,
        shear=0.1,
        perspective=0.001,
        flipud=0.0,
        fliplr=0.2,
        mosaic=0.9,
        mixup=0.1,
        resume=False        # <-- ❗ Don't resume, this is a fresh start
    )
