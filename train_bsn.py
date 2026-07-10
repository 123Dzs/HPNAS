import csv
import math
import os
from torch.optim.lr_scheduler import ReduceLROnPlateau

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam, SGD
from metrics import (calculate_PR, custom_mcloss_refine, calculate_metrics)
from tqdm import tqdm
from load_data import load_datalist_LII, load_integrateddata_LII, load_truthdata
import random
import numpy as np

from HPNAS_model import HPNAS_Architecture


def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def shuffling(x, y, w, z):

    list_length = len(x)

    indices = list(range(list_length))
    random.shuffle(indices)


    x_shuffled = [x[i] for i in indices]
    y_shuffled = [y[i] for i in indices]
    w_shuffled = [w[i] for i in indices]
    z_shuffled = [z[i] for i in indices]

    return x_shuffled, y_shuffled, w_shuffled, z_shuffled


class CustomDataset(Dataset):
    def __init__(self, list_x, list_y, width, height):

        self.list_x = list_x
        self.list_y = list_y
        self.width = width
        self.height = height

    def __len__(self):

        return len(self.list_x)

    def __getitem__(self, index):

        x_path = self.list_x[index]
        y_path = self.list_y[index]

        inte_data = load_integrateddata_LII(x_path, self.width, self.height)
        truth_data = load_truthdata(y_path)

        # inte_data = inte_data[[0, 2], :, :]

        inte_data = inte_data.reshape(2, self.height, self.width)
        truth_data = truth_data.reshape(1, self.height, self.width)

        return inte_data, truth_data


def print_metrics(epoch, num_epochs, metrics, category_map, stage="train"):

    print(f"\n{stage.capitalize()} Epoch {epoch + 1}/{num_epochs} Metrics:")
    print(f"{'Class':<20}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}{'IoU':<12}")

    for c in range(len(category_map) - 1):
        class_name = category_map[c+1]
        print(
            f"{class_name:<20}{metrics[c, 0]:<12.4f}{metrics[c, 1]:<12.4f}{metrics[c, 2]:<12.4f}{metrics[c, 3]:<12.4f}")
    print(
        f"{'Mean':<20}{metrics[-1, 0]:<12.4f}{metrics[-1, 1]:<12.4f}{metrics[-1, 2]:<12.4f}{metrics[-1, 3]:<12.4f}")


def update_tau(epoch, total_epochs, min_tau=0.01, max_tau=1.0, decay_factor=5.0):
    return max(min_tau, max_tau * math.exp(-decay_factor * epoch / total_epochs))


if __name__ == "__main__":

    if torch.cuda.is_available():
        print("GPU Available: True")
        device = torch.device("cuda")
    else:
        print("GPU Available: False")
        device = torch.device("cpu")

    torch.manual_seed(42)
    random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    """ Directory for storing files """
    create_dir("files")
    model_base_dir = "files/ShuttleNet_NAS_Architecture_preprocess"
    create_dir(model_base_dir)

    iou_model_dir = os.path.join(model_base_dir, "IoU_best")
    loss_model_dir = os.path.join(model_base_dir, "loss_best")
    epoch_model_dir = os.path.join(model_base_dir, "epoch")
    create_dir(iou_model_dir)
    create_dir(loss_model_dir)
    create_dir(epoch_model_dir)

    """ Hyperparameters """
    batch_size = 4
    lr = 5e-4
    num_epochs = 60
    num_classes = 9
    input_channels = 3
    dt_loss_ratio = 0.0
    cm_loss_ratio = 1.0
    tau_init = 1.0
    category_map = {
        0: "background",
        1: "crack",
        2: "pothole",
        3: "sealed crack",
        4: "marking",
        5: "expansion joint",
        6: "patch",
        7: "manhole cover",
        8: "scratch",
    }
    H = 256
    W = 512

    """ Load Dataset """
    train_path = r".\new_data\train"
    valid_path = r".\new_data\validation"

    train_3D, train_2D, train_LII, train_truth = load_datalist_LII(train_path)
    train_3D, train_2D, train_LII, train_truth = shuffling(train_3D, train_2D, train_LII, train_truth)
    valid_3D, valid_2D, valid_LII, valid_truth = load_datalist_LII(valid_path)

    print(f"Train: {len(train_3D)}-{len(train_2D)}-{len(train_LII)}-{len(train_truth)}")
    print(f"Valid: {len(valid_3D)}-{len(valid_2D)}-{len(valid_LII)}-{len(valid_truth)}")

    train_dataset = CustomDataset(train_3D, train_truth, width=W, height=H)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    valid_dataset = CustomDataset(valid_3D, valid_truth, width=W, height=H)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    """ Load Model """
    model = HPNAS_Architecture(min_ch=16, in_channels=input_channels, num_classes=num_classes, tau_init=tau_init).to(device)

    model_curpath = os.path.join(iou_model_dir, "model_best_epoch_5.pth")
    if os.path.exists(model_curpath):
        model.load_state_dict(torch.load(model_curpath, map_location=device))
        print('------------------Loaded the model--------------------')

    """ Optimizer """
    optimizer = Adam(model.parameters(), lr=lr)

    """ Scheduler """
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.8, min_lr=1e-6, patience=5)

    print('------------------Start Training--------------------')
    with open(os.path.join(model_base_dir, 'train_scores.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', "lr",
                         'train_loss', "train_mean_f1", "train_mean_iou",
                         'val_loss', "val_mean_f1", "val_mean_iou"])
        best_loss = float('inf')
        best_iou = 0.0
        for epoch in range(num_epochs):
            model.train()

            model.set_epoch(epoch + 1)
            model.reset_selection_counters()

            train_loss = 0
            train_mean_f1 = 0.0
            train_mean_iou = 0.0

            " train_total_category_PR -> [TP, FP, FN] include metrics of each category "
            train_total_category_PR = np.zeros(shape=(num_classes, 3), dtype=int)

            " train_metrics -> [Precision, Recall, F1, IoU]  include metrics of each category and mean metrics of all category "
            train_metrics = np.zeros(shape=(num_classes, 4), dtype=float)

            with tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}', unit="batch") as pbar:
                for images, masks in pbar:
                    optimizer.zero_grad()

                    if torch.cuda.is_available():
                        images, masks = images.to(device), masks.to(device)
                    input_images = images

                    """ forward [B, C, H, W] """
                    outputs = model(input_images)
                    arch_reg = model.architecture_regularization_loss()

                    loss = custom_mcloss_refine(masks, outputs, num_classes)

                    total_loss = cm_loss_ratio * loss + arch_reg
                    model.update_round_performance(loss)

                    total_loss.backward()
                    optimizer.step()

                    train_loss += total_loss.item()

                    """ Calculate metrics """
                    category_PR = calculate_PR(outputs, masks, num_classes)

                    train_total_category_PR = train_total_category_PR + category_PR
                    train_metrics = calculate_metrics(train_total_category_PR, num_classes)

                    train_mean_f1 = train_metrics[num_classes - 1, 2]
                    train_mean_iou = train_metrics[num_classes - 1, 3]

                    pbar.set_postfix(
                        loss=f"{train_loss / (pbar.n + 1):.3f}",
                        mean_f1_Score=f"{train_mean_f1:.3f}",
                        mean_iou=f"{train_mean_iou:.3f}"
                    )

            """ Print metrics """
            print_metrics(epoch, num_epochs, train_metrics, category_map, stage="train")
            train_loss = train_loss / len(train_loader)

            """ save each epoch models """
            save_each_models = True
            if save_each_models and (epoch+1) % 5 == 0 :
                model_save_path = os.path.join(epoch_model_dir, f"model_epoch_{epoch + 1}.pth")
                torch.save(model.state_dict(), model_save_path)
                print(f"Model for epoch {epoch + 1} saved to {model_save_path}")

            model.update_global_selection()

            print(f"Epoch {epoch+1} - Tau: {model.tau:.3f}")
            total_conv = model.global_conv_selection_count.sum().item()
            total_act = model.global_act_selection_count.sum().item()
            total_deconv = model.global_deconv_selection_count.sum().item()
            total_deact = model.global_act_deconv_selection_count.sum().item()
            total_down = model.global_down_selection_count.sum().item()
            total_downact = model.global_down_act_selection_count.sum().item()
            total_gate = model.global_gate_selection_count.sum().item()

            print(f"Global Round Number: {model.current_round_selected + 2}")
            current_epoch_selection_count = model.current_epoch_selection_count
            current_epoch_selection_count = current_epoch_selection_count.cpu().numpy().tolist()
            print(  f"Current_epoch_selection_count: {current_epoch_selection_count}")

            if total_conv > 0:
                conv_ratio = model.global_conv_selection_count / total_conv
                print(f"Global Conv Selection Ratio: {conv_ratio.tolist()}")

            if total_act > 0:
                act_ratio = model.global_act_selection_count / total_act
                print(f"Global Act Selection Ratio: {act_ratio.tolist()}")

            if total_deconv > 0:
                deconv_ratio = model.global_deconv_selection_count / total_deconv
                print(f"Global DeConv Selection Ratio: {deconv_ratio.tolist()}")

            if total_deact > 0:
                deact_ratio = model.global_act_deconv_selection_count / total_deact
                print(f"Global DeConvAct Selection Ratio: {deact_ratio.tolist()}")

            if total_down > 0:
                down_ratio = model.global_down_selection_count / total_down
                print(f"Global Down Selection Ratio: {down_ratio.tolist()}")

            if total_downact > 0:
                downact_ratio = model.global_down_act_selection_count / total_downact
                print(f"Global DownAct Selection Ratio: {downact_ratio.tolist()}")

            if total_gate > 0:
                gate_ratio = model.global_gate_selection_count / total_gate
                print(f"Global GateMem Selection Ratio: {gate_ratio.tolist()}")

            print('------------------Start Validation--------------------')
            model.eval()
            valid_loss = 0.0
            valid_mean_f1 = 0.0
            valid_mean_iou = 0.0
            valid_total_category_PR = np.zeros(shape=(num_classes, 3), dtype=int)
            valid_metrics = np.zeros(shape=(num_classes, 4), dtype=float)

            with torch.no_grad():
                with tqdm(valid_loader, desc=f'Valid Epoch {epoch + 1}/{num_epochs}', unit="batch") as pbar_val:
                    for images, masks in pbar_val:
                        if torch.cuda.is_available():
                            images, masks = images.to(device), masks.to(device)
                        input_images = images
                        outputs = model(input_images)
                        loss = custom_mcloss_refine(masks, outputs, num_classes)

                        total_loss = cm_loss_ratio * loss

                        valid_loss += total_loss.item()

                        """ Calculate metrics """
                        category_PR = calculate_PR(outputs, masks, num_classes)

                        valid_total_category_PR = valid_total_category_PR + category_PR
                        valid_metrics = calculate_metrics(valid_total_category_PR, num_classes)

                        valid_mean_f1 = valid_metrics[num_classes-1, 2]
                        valid_mean_iou = valid_metrics[num_classes-1, 3]

                        pbar_val.set_postfix(
                            loss=f"{valid_loss / (pbar_val.n + 1):.3f}",
                            mean_f1_Score=f"{valid_mean_f1:.3f}",
                            mean_iou=f"{valid_mean_iou:.3f}"
                        )

                """ Print metrics """
                print_metrics(epoch, num_epochs, valid_metrics, category_map, stage="validation")
                valid_loss = valid_loss / len(valid_loader)

                """ Write to CSV """
                writer.writerow([
                    epoch + 1,
                    optimizer.param_groups[0]['lr'],
                    train_loss, train_mean_f1, train_mean_iou,
                    valid_loss, valid_mean_f1, valid_mean_iou,
                ])
                f.flush()

            """ Save best model """
            if valid_mean_iou > best_iou:
                 print(f'Validation IOU increased ({best_iou:.6f} --> {valid_mean_iou:.6f}). ')
                 best_iou = valid_mean_iou
                 torch.save(model.state_dict(), os.path.join(iou_model_dir, f"model_best_epoch_{epoch + 1}.pth"))
                 print(f"Model for epoch {epoch + 1} saved to {iou_model_dir}")
            else:
                 print(f'IOU did not improved from {best_iou:.6f}')

            if valid_loss < best_loss:
                 print(f'Validation loss decreased ({best_loss:.6f} --> {valid_loss:.6f}). ')
                 best_loss = valid_loss
                 torch.save(model.state_dict(), os.path.join(loss_model_dir, f"model_best_epoch_{epoch + 1}.pth"))
                 print(f"Model for epoch {epoch + 1} saved to {loss_model_dir}")
            else:
                 print(f'loss did not decreased from {best_loss:.6f}')

            """ Update lr """
            scheduler.step(valid_loss)
            print("LR：", optimizer.param_groups[0]['lr'])

            """ Update tau"""
            current_tau = update_tau(epoch + 1, num_epochs, min_tau=0.1, max_tau=tau_init, decay_factor=3.0)
            model.set_tau(current_tau)




