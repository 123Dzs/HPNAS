import os
import torch
import math
import numpy as np
import struct as st
from PIL import Image
import torchvision.transforms as transforms
import cv2
from glob import glob

from tqdm import tqdm


def convert3DToGray2D(img_3D):

    img_3D = img_3D.detach().clone()

    img_h, img_w = img_3D.shape

    Max3D = torch.max(img_3D)
    Min3D = torch.min(img_3D)

    img_2D = torch.zeros((img_h, img_w), dtype=torch.uint8)

    pos_mask = img_3D >= 0.0
    pos_val = ((img_3D[pos_mask] * 127.0) / Max3D + 128.0).floor()

    neg_mask = img_3D < 0.0
    neg_val = (128.0 - (128.0 * img_3D[neg_mask] / Min3D)).floor()

    img_2D[pos_mask] = pos_val.byte()
    img_2D[neg_mask] = neg_val.byte()

    return img_2D


def load_3ddata(filename, width, height):
    try:
        with open(filename, 'rb') as fp:
            EleByte = fp.read(4 * width * height)
            Fmt = '@' + str(width * height) + 'f'
            Val = st.unpack_from(Fmt, EleByte)

            np_array = np.array(Val, dtype=np.float32).reshape((height, width))

            tensor = torch.tensor(np_array)
            return tensor
    except FileNotFoundError:
        print('Not Found ' + filename)
    except OSError:
        print('Failed to read ' + filename)
    except Exception as e:
        print(f'Unknown error for {filename}: {str(e)}')


def load_3dimage(filename, width, height):
    raw_3d = load_3ddata(filename, width, height)
    if raw_3d is not None:
        img_3d = convert3DToGray2D(raw_3d)
        return img_3d
    else:
        return None


def load_2Dimage(filename):
    try:
        img_2D = Image.open(filename).convert('L')  # 灰度图像

        img_array = np.array(img_2D)

        img_tensor = torch.tensor(img_array, dtype=torch.float32)

        img_tensor = img_tensor.unsqueeze(0)

        return img_tensor

    except FileNotFoundError:
        print('File not found: ' + filename)
        return None
    except OSError:
        print('Failed to read ' + filename)
        return None
    except Exception as e:
        print(f'Unknown error for {filename}: {str(e)}')
        return None

def load_truthimage(filename):
    try:
        truth = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if truth is not None:

            truth_tensor = torch.from_numpy(truth).to(torch.int)
            return truth_tensor
        else:
            print(f'Image could not be loaded from {filename}')
            return None

    except FileNotFoundError:
        print('File not found: ' + filename)
    except OSError:
        print('Failed to read ' + filename)
    except Exception as e:
        print(f'Unknown error for {filename}: {str(e)}')



def load_truthdata(path_truth):

    if isinstance(path_truth, bytes):
        path_truth = path_truth.decode()

    data_truth = load_truthimage(path_truth)

    data_truth = data_truth.to(dtype=torch.int32)

    data_truth = torch.unsqueeze(data_truth, -1)

    return data_truth



def load_integrateddata_LII(path_3D, width, height):
    if isinstance(path_3D, bytes):
        path_3D = path_3D.decode()

    data_3D = load_3ddata(path_3D, width, height)
    data_3D = torch.unsqueeze(data_3D, 0)  #  [batch_size, 1,height, width]

    fname = os.path.basename(path_3D).split(".")[0]

    modified_fname = fname.replace("3D", "2D")
    path_2D = os.path.join(os.path.dirname(os.path.dirname(path_3D)), "2D", modified_fname + ".jpg")
    data_2D = load_2Dimage(path_2D)
    data_2D = ((data_2D.to(torch.float32) - 127.5) / 127.5) * 3  # -3~3

    path_LII = os.path.join(os.path.dirname(os.path.dirname(path_3D)), "LII", fname + ".jpg")
    data_LII = load_2Dimage(path_LII)
    data_LII = ((data_LII.to(torch.float32) - 127.5) / 127.5) * 3

    # [channels, height, width]
    data_inte = torch.cat([data_3D, data_LII, data_2D], dim=0)

    return data_inte



def load_integrateddata_cp(path_3D, path_identify, width, height):
    if isinstance(path_3D, bytes):
        path_3D = path_3D.decode()

    #3D
    data_3D = load_3ddata(path_3D, width, height)
    data_3D = torch.unsqueeze(data_3D, 0)  # [1, height, width]

    fname = os.path.basename(path_3D).split(".")[0]
    modified_2d_fname = fname.replace("3D", "2D")

    # 2D
    path_2D = os.path.join(os.path.dirname(os.path.dirname(path_3D)), "2D", modified_2d_fname + ".jpg")
    data_2D = load_2Dimage(path_2D)
    data_2D = ((data_2D.to(torch.float32) - 127.5) / 127.5) * 3

    path_LII = os.path.join(os.path.dirname(os.path.dirname(path_3D)), "LII", fname + ".jpg")
    data_LII = load_2Dimage(path_LII)
    data_LII = ((data_LII.to(torch.float32) - 127.5) / 127.5) * 3

    #identify result
    # data_identify_result = load_2Dimage(path_identify)
    # data_identify_result = data_identify_result.to(torch.float32)

    # data_inte = torch.cat([data_3D, data_LII, data_2D, data_identify_result], dim=0)
    data_inte = torch.cat([data_3D, data_LII, data_2D], dim=0)

    return data_inte


def load_datalist(path):
    """Loading the images and masks."""
    list_3D = sorted(glob(os.path.join(path, "3D", "*.bin")))
    list_2D = sorted(glob(os.path.join(path, "2D", "*.jpg")))
    list_truth = sorted(glob(os.path.join(path, "Truth", "*.png")))

    return list_3D, list_2D, list_truth


def load_datalist_LII(path):
    """Loading the images and masks."""
    list_3D = sorted(glob(os.path.join(path, "3D", "*.bin")))
    list_2D = sorted(glob(os.path.join(path, "2D", "*.jpg")))
    list_LII = sorted(glob(os.path.join(path, "LII", "*.jpg")))
    list_truth = sorted(glob(os.path.join(path, "Truth", "*.png")))

    return list_3D, list_2D, list_LII, list_truth


def load_datalist_cp_probs(path):

    list_3D_files = sorted(glob(os.path.join(path, "3D", "DL3D*.bin")))

    list_3D = []
    list_identify = []
    list_truth = []

    identify_dir = os.path.join(path, "identify_result_prob")
    truth_dir = os.path.join(path, "Truth")

    for path_3d in tqdm(list_3D_files, desc="3D"):
        fname = os.path.basename(path_3d)  # "DL3D00000000.bin"
        basename_3d = os.path.splitext(fname)[0]  # "DL3D00000000"

        pattern_identify = os.path.join(identify_dir, f"{basename_3d}*.npy")

        list_id = sorted(glob(pattern_identify))

        modified_truth_fname = basename_3d.replace("3D", "2D")
        pattern_truth = os.path.join(truth_dir, f"{modified_truth_fname}.png")

        for id_path in list_id:
            list_3D.append(path_3d)
            list_identify.append(id_path)
            list_truth.append(pattern_truth)

    return list_3D, list_identify, list_truth
