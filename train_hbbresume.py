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
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/1.0simobb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/2.0sim_hdpad_obb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/2.0sim_hdpad_obb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/4.0sim_sdp2_obb.yaml")

    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky32LLviphbb/1.0sim_hfpsdpP3.yaml")
    model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyhbbLLvip/1.2sim_hfp1_sdp3/weights/best.pt")
    model.train(
        data="/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/datasets/LLVIP.yaml",
    
        device="0,6",

    
        name = "1.2sim_hfp1_sdp3",
        resume=True,
        fraction=1, # 只用全部数据的 ？% 进行训练 (0.1-1)
    )

# CUDA_VISIBLE_DEVICES=7 python train_obbDN.py