from ultralytics import YOLO

model = YOLO('runs/detect/train/weights/best.pt')  # or last.pt if you prefer

results = model(r"C:\Users\sahar\Downloads\sanction\sanction letter.pdf", save=True, conf=0.4)
