import time

import torch
import torch.nn.functional as F
import numpy as np


def custom_mcloss_refine(y_true, y_pred, num_classes):
    # Ensure the input y_pred is softmax probabilities along class dimension (which should be dim=1 for N, C, H, W)

    y_true = y_true.squeeze(1)
    y_true = y_true.long()
    # One-hot encode y_true; it should have shape [N, H, W]
    y_true_hot = F.one_hot(y_true, num_classes=num_classes).permute(0, 3, 1, 2).float()  # Reshape to [N, C, H, W]
    # Calculate the cross-entropy part
    cross_loss = -y_true_hot * torch.log(y_pred + 1e-15)

    # Coefficients for modifying the loss based on prediction confidence
    Ones = torch.ones_like(y_true_hot)
    Coef = torch.where(y_true_hot == Ones, (1.0 - y_pred) ** 2, y_pred ** 2)

    # Apply coefficient to the cross-entropy loss
    cross_loss = cross_loss * Coef
    # Sum across the class dimension
    cross_loss = cross_loss.sum(dim=1)

    crack = (y_true == 1)

    # Adjusting the weights
    cross_loss = torch.where(crack, 2.0 * cross_loss, cross_loss)

    # Reduce the mean loss across all dimensions
    fin_loss = cross_loss.mean()

    return fin_loss


def Confuse_Matrix_Fast(y_pred, y_true, num_class):

    predict = torch.argmax(y_pred, dim=1)  #  (batch_size, height, width)
    truth = torch.squeeze(y_true, dim=1) #  (batch_size, height, width)

    batch_size, height, width = predict.shape
    Confuse_Matrix = np.zeros((batch_size, num_class, num_class), dtype=int)

    # Flatten and compute pair indices
    for b in range(batch_size):
        p_flat = predict[b].view(-1).cpu().numpy()
        t_flat = truth[b].view(-1).cpu().numpy()
        idx = t_flat * num_class + p_flat
        counts = np.bincount(idx, minlength=num_class*num_class)
        Confuse_Matrix[b] = counts.reshape(num_class, num_class)

    return Confuse_Matrix


def calculate_PR(y_pred, y_true, num_class):

    category_PR = np.zeros(shape=(num_class, 3), dtype=int)
    Confuse_Matrix_result = Confuse_Matrix_Fast(y_pred, y_true, num_class)

    for b in range(Confuse_Matrix_result.shape[0]):
        for c in range(num_class):
            TP = Confuse_Matrix_result[b, c, c]
            FP = np.sum(Confuse_Matrix_result[b, :, c]) - TP
            FN = np.sum(Confuse_Matrix_result[b, c, :]) - TP

            category_PR[c, 0] += TP
            category_PR[c, 1] += FP
            category_PR[c, 2] += FN

    return category_PR


def calculate_metrics(category_PR, num_classes):

    metrics = np.zeros(shape=(num_classes, 4), dtype=float)

    for c in range(1, num_classes):
        TP, FP, FN = category_PR[c]

        # Precision, Recall, F1, IoU
        precision_class = TP / (TP + FP + 1e-6)
        recall_class = TP / (TP + FN + 1e-6)
        f1_class = 2 * precision_class * recall_class / (precision_class + recall_class + 1e-6)
        iou_class = TP / (TP + FP + FN + 1e-6)

        metrics[c-1, 0] = precision_class
        metrics[c-1, 1] = recall_class
        metrics[c-1, 2] = f1_class
        metrics[c-1, 3] = iou_class

    # mean value
    metrics[num_classes-1, :] = np.mean(metrics[:num_classes-1, :], axis=0)

    return metrics




