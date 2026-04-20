from ultralytics import YOLO

# 加载训练好的模型
model = YOLO(r"C:\Users\23830\Desktop\yolo-marine\yolo-marine\runs\detect\train\weights\best.pt")

# 预测单张图像并显示/保存结果
results = model.predict(
    source=r"C:\Users\23830\Desktop\yolo-marine\yolo-marine\instance_version\val\images\vid_000002_frame0000020.jpg",
    save=True,      # 保存带框的图像到本地
    show=True,      # 弹出窗口显示带框的图像
    conf=0.25
)