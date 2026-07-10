import os
import numpy as np
import torch
from models.HPNAS_model import HPNAS_Architecture


def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def set_seed(seed=42):

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


if __name__ == "__main__":
    """ GPU """
    if torch.cuda.is_available():
        print("GPU Available: True")
        device = torch.device("cuda")
    else:
        print("GPU Available: False")
        device = torch.device("cpu")

    set_seed(42)

    """ Directory for storing files """
    model_base_dir = "files/HPNAS_Architecture"

    H = 256
    W = 512
    Num_Class = 9
    input_channels = 3 + 9

    """ Loading model """
    model_path = os.path.join(os.path.join(model_base_dir, "IoU_best"), "model_best_epoch_21.pth")
    model = HPNAS_Architecture(min_ch=16, in_channels=input_channels, num_classes=Num_Class, tau_init=1.0)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print('------------------Loaded the model--------------------')
    model.to(device)
    model.prune_model()

    model.eval()

    batch_size = 1
    example_input = torch.randn(batch_size, input_channels, H, W).to(device)

    onnx_path = os.path.join(model_base_dir, "CRN_NAS_best.onnx")
    torch.onnx.export(
        model,
        example_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=11,
        export_params=True,
        do_constant_folding=True
    )










