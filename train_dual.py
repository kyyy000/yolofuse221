from ultralytics import YOLO
import os
import torch
torch.cuda.empty_cache()
# 关键：解决碎片化，并设置显存分配器的行为
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
if __name__ == "__main__":
    # model = YOLO("ultralytics/cfg/models/fuse/easy-fuse.yaml")
    model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/fuse/DEYOLO.yaml")
    torch.cuda.empty_cache()  # 再次清理显存碎片
    model.train(
        data="/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/datasets/LLVIP.yaml",
        ch=6, # 多模态时设置为 6 ，单模态时设置为 3
        imgsz=640,
        epochs=100,
        batch=2,
        close_mosaic=0,
        workers=2,
        device="2,7",
        # cache = False,
        optimizer="SGD",
        patience=0,
        amp=False,
        cache=True, # disk 硬盘，速度稍快精度可复现；ram/True 内存，速度快但精度不可复现
        project="runs/LLVIPtrain",
        name="easy-fuse",
        resume=False,
        fraction=1, # 只用全部数据的 ？% 进行训练 (0.1-1)
    )
