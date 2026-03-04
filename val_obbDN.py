from ultralytics import YOLO
import os
import torch
torch.cuda.empty_cache()
# 关键：解决碎片化，并设置显存分配器的行为
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
if __name__ == "__main__":
    # model = YOLO("ultralytics/cfg/models/fuse/easy-fuse.yaml")
    
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/DNOBBtrain/DEYOLO/weights/best.pt")
    model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyobbtrain/3.0sim_hdpad_sdp_obb4/weights/best.pt")
    # runs/kyobbtrain/3.0sim_hdpad_sdp_obb4
    torch.cuda.empty_cache()  # 再次清理显存碎片
    model.val(
        device="3",
        data="/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/datasets/Dronenightobball.yaml",
        ch=6,  # 多模态时设置为 6 ，单模态时设置为 3
        project="runs/DNOBBval",
        amp=True,
        # cache=False,
        # imgsz=320,
        batch=2,
        name="kyval",
        # close_mosaic=0
        workers=0,     # 减少显存抖动
        half=True,
    )
   
    
