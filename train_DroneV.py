from ultralytics import YOLO
import os
import torch

torch.cuda.empty_cache()
# 关键：解决碎片化，并设置显存分配器的行为
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
if __name__ == "__main__":
    # model = YOLO("ultralytics/cfg/models/fuse/easy-fuse.yaml")3.0sim_hdpad_sdp_obb
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/fuse/DEYOLO.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/3.0sim_hdpad_sdp_obb.yaml")
    model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/1.0simobb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/4.0sim_sdp2_obb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/2.0sim_hdpad_obb.yaml")

   result = model.train(
        data="/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/datasets/DroneVehicle.yaml",
        ch=6, # 多模态时设置为 6 ，单模态时设置为 3
        imgsz=640,
        epochs=300,
        batch=16,
        close_mosaic=20,
        workers=4,
        device="5,3",
        # cache = False,
        optimizer="SGD",
        patience=50,
        # cache = False, # disk 硬盘，速度稍快精度可复现；ram/True 内存，速度快但精度不可复现
        # cache = False, # disk 硬盘，速度稍快精度可复现；ram/True 内存，速度快但精度不可复现
        amp=True,
        # cache=True, # disk 硬盘，速度稍快精度可复现；ram/True 内存，速度快但精度不可复现
        project="runs/kyDroneVehicle",
        name="1.0simobbv3",
        # name = "2.0sim_hdpad_obbv3",
        # name ="4.0sim_sdp2_obbv3",
        # name = "3.0sim_hdpad_sdp_obbv3",
        resume=False,
        fraction=1, # 只用全部数据的 ？% 进行训练 (0.1-1)
    )