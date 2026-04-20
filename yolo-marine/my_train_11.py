from ultralytics import YOLO

if __name__ == '__main__':
    # 1. 加载自定义模型结构并加载官方预训练权重
    model = YOLO(
        model=r'C:/Users/23830/Desktop/yolo-marine/yolo-marine/ultralytics/cfg/models/11/my_yolo11_MixStructure.yaml',
        task='detect'
    ).load(r'C:/Users/23830/Desktop/yolo-marine/yolo-marine/yolo11n.pt')

    # 2. 开始训练
    model.train(
        data=r'C:/Users/23830/Desktop/yolo-marine/yolo-marine/instance_version/data.yaml',  # 改为数据集配置文件
        epochs=180,
        cos_lr=True,
        imgsz=416,
        batch=128
    )

