from ultralytics import YOLO
import os
import torch

torch.cuda.empty_cache()
# 关键：解决碎片化，并设置显存分配器的行为
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
if __name__ == "__main__":
    # model = YOLO("ultralytics/cfg/models/fuse/easy-fuse.yaml")3.0sim_hdpad_sdp_obb
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/fuse/DEYOLO.yaml")
    # 4.0sim_sdp2_obbv3
    # /home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyDroneVehicle/3.0sim_hdpad_sdp_obbv3/weights
    model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyobbDNight32/1.0sim_hfpsdpP3/weights/last.pt")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyobbDNight32/2.0fftsim_hfp0.5_sdp22/weights/last.pt")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyobbDNight32/0simhf_sdp2_obb/weights/last.pt")


    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/runs/kyDroneVehicle/1.0simobbv32/weights/last.pt")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/1.0simobb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/4.0sim_sdp2_obb.yaml")
    # model = YOLO("/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/models/ky/2.0sim_hdpad_obb.yaml")

    model.train(
        # data="/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/datasets/DroneVehicle.yaml",
        data="/home/b311/data1/26-yankaiyue/pro/YOLOFuse/ultralytics/cfg/datasets/Dronenightobball.yaml",
        ch=6, # 多模态时设置为 6 ，单模态时设置为 3
        # workers=4,
        device="5,7",
        val = False,
        resume=True,
    )
