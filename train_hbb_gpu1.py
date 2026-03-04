import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from ultralytics import YOLO
import torch


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.set_device(0)  # 逻辑0 == 物理GPU1（由CUDA_VISIBLE_DEVICES映射）
        torch.cuda.empty_cache()

    # model = YOLO("ultralytics/cfg/models/fuse/easy-fuse.yaml")3.0sim_hdpad_sdp_obb
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/fuse/DEYOLO.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/3.0sim_hdpad_sdp_obb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/1.0simobb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/2.0sim_hdpad_obb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/2.0sim_hdpad_obb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/4.0sim_sdp2_obb.yaml")

    model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky32LLviphbb/1.2sim_hfp1_sdp3.yaml")

    # model=YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky32LLviphbb/1.1sim_hfp0.5_sdp3.yaml")


    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky32/1.0sim_hfpsdpP3.yaml")

    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky32/0simhf_sdp2_obb.yaml")
    model.train(
        data="/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/datasets/LLVIP.yaml",
        ch=6, # 多模态时设置为 6 ，单模态时设置为 3
        imgsz=640,
        epochs=250,
        batch=16,
        close_mosaic=10,
        workers=2,
        device=0,

        # cache = False,
        optimizer="SGD",
        patience=50,
        # cache = False, # disk 硬盘，速度稍快精度可复现；ram/True 内存，速度快但精度不可复现
        # cache = False, # disk 硬盘，速度稍快精度可复现；ram/True 内存，速度快但精度不可复现
        amp=True,
        # cache=True, # disk 硬盘，速度稍快精度可复现；ram/True 内存，速度快但精度不可复现
        project="runs/kyhbbLLvip",
        # name="1.0simobbv3_250_clo10",
        # name = "2.0sim_hdpad_obbv3",
        # name = "2.0sim_hdpad_obbv3",
        # name = "3.0sim_hdpad_sdp_obb",
        # name ="4.0sim_sdp2_obbv3",


        # name = "1.0sim_hfpsdpP3",
        name = "1.2sim_hfp1_sdp3",
        # name="1.1sim_hfp0.5_sdp3",

        resume=False,
        fraction=1, # 只用全部数据的 ？% 进行训练 (0.1-1)
    )

# python train_obbDN_gpu1.py
