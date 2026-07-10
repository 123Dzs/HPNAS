import os

import torchvision
from thop import profile, clever_format
from torch import nn
import torch
from torch.nn import Conv2d, MaxPool2d, ConvTranspose2d
from torchvision import datasets, transforms
from torch import cat
from torch.nn import functional as F
from torch import Tensor

kernel_size = 3
padding = (kernel_size - 1) // 2


class DifferentiableConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 1,
                 padding: int = 1, tau: float = 1.0):
        super().__init__()
        self.tau = tau
        self.padding = padding

        self.conv_ops = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      stride=stride, padding=padding),
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size,
                          stride=stride, padding=padding, groups=in_channels),
                nn.Conv2d(in_channels, out_channels, 1)
            )
        ])

        self.activations = nn.ModuleList([
            nn.GELU(),
            nn.LeakyReLU(),
            nn.SiLU(),
            nn.ReLU(inplace=True),
        ])

        self.bn = nn.BatchNorm2d(out_channels)

        self.conv_alpha = nn.Parameter(torch.randn(len(self.conv_ops)) * 0.05, requires_grad=True)
        self.act_alpha = nn.Parameter(torch.randn(len(self.activations)) * 0.05, requires_grad=True)

        self.register_buffer('conv_selection_count', torch.zeros(len(self.conv_ops)))
        self.register_buffer('act_selection_count', torch.zeros(len(self.activations)))

        self.conv_idx = None
        self.act_idx = None

    def forward(self, x: Tensor) -> Tensor:

        if self.training:

            conv_weights = F.gumbel_softmax(self.conv_alpha, tau=self.tau, hard=True)
            self.conv_idx = torch.argmax(conv_weights)

            act_weights = F.gumbel_softmax(self.act_alpha, tau=self.tau, hard=True)
            self.act_idx = torch.argmax(act_weights)
        else:
            self.conv_idx = torch.argmax(self.conv_alpha)
            self.act_idx = torch.argmax(self.act_alpha)

        if self.training:
            self.conv_selection_count[self.conv_idx] += 1
            self.act_selection_count[self.act_idx] += 1

        conv_op = self.conv_ops[self.conv_idx]
        conv_output = conv_op(x)

        x = self.bn(conv_output)

        act_func = self.activations[self.act_idx]
        x = act_func(x)

        return x

    def regularization_loss(self):

        conv_probs = F.softmax(self.conv_alpha, dim=0)
        conv_entropy = -torch.sum(conv_probs * torch.log(conv_probs + 1e-9))

        act_probs = F.softmax(self.act_alpha, dim=0)
        act_entropy = -torch.sum(act_probs * torch.log(act_probs + 1e-9))

        return 0.1 * (conv_entropy + act_entropy)

    def prune_unused_ops(self):

        conv_idx = torch.argmax(self.conv_alpha).item()
        act_idx = torch.argmax(self.act_alpha).item()
        print("Pruning - Conv idx:", conv_idx, "Act idx:", act_idx)

        selected_conv = self.conv_ops[conv_idx]
        if isinstance(selected_conv, nn.Sequential):
            self.conv = nn.Sequential(*list(selected_conv.children()))
        else:
            self.conv = selected_conv

        self.activation = self.activations[act_idx]

        del self.conv_ops
        del self.activations
        del self.conv_alpha
        del self.act_alpha
        del self.conv_selection_count
        del self.act_selection_count

        self.forward = self.pruned_forward

    def pruned_forward(self, x: Tensor) -> Tensor:

        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x


class commonconv_operation(nn.Module):
    def __init__(self, in_channels, out_channels, tau=1.0):
        super(commonconv_operation, self).__init__()
        self.tau = tau

        self.conv = DifferentiableConvBlock(in_channels, out_channels, kernel_size, tau= self.tau)

    def forward(self, x):
        x = self.conv(x)

        return x


class DifferentiableDeconvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 2,
                 padding: int = 1, output_padding: int = 1, tau: float = 1.0):
        super().__init__()
        self.tau = tau
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

        self.deconv_ops = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding,
                                   output_padding=output_padding),
                nn.BatchNorm2d(out_channels)
            ),

            nn.Sequential(
                nn.Upsample(scale_factor=stride, mode='bilinear', align_corners=True)
            ),
        ])

        self.activations = nn.ModuleList([
            nn.GELU(),
            nn.LeakyReLU(),
            nn.SiLU(),
            nn.ReLU(inplace=True),
        ])

        self.deconv_alpha = nn.Parameter(torch.randn(len(self.deconv_ops)) * 0.05, requires_grad=True)
        self.act_alpha = nn.Parameter(torch.randn(len(self.activations)) * 0.05, requires_grad=True)

        self.register_buffer('deconv_selection_count', torch.zeros(len(self.deconv_ops)))
        self.register_buffer('deact_selection_count', torch.zeros(len(self.activations)))

        self.deconv_idx = None
        self.act_idx = None

    def forward(self, x: Tensor) -> Tensor:
        if self.training:

            deconv_weights = F.gumbel_softmax(self.deconv_alpha, tau=self.tau, hard=True)
            self.deconv_idx = torch.argmax(deconv_weights)

            act_weights = F.gumbel_softmax(self.act_alpha, tau=self.tau, hard=True)
            self.act_idx = torch.argmax(act_weights)
        else:

            self.deconv_idx = torch.argmax(self.deconv_alpha)
            self.act_idx = torch.argmax(self.act_alpha)

        if self.training:
            self.deconv_selection_count[self.deconv_idx] += 1
            self.deact_selection_count[self.act_idx] += 1

        deconv_op = self.deconv_ops[self.deconv_idx]
        x = deconv_op(x)

        act_func = self.activations[self.act_idx]
        x = act_func(x)

        return x

    def regularization_loss(self):

        deconv_probs = F.softmax(self.deconv_alpha, dim=0)
        deconv_entropy = -torch.sum(deconv_probs * torch.log(deconv_probs + 1e-9))

        act_probs = F.softmax(self.act_alpha, dim=0)
        act_entropy = -torch.sum(act_probs * torch.log(act_probs + 1e-9))

        return 0.1 * (deconv_entropy + act_entropy)

    def prune_unused_ops(self):

        deconv_idx = torch.argmax(self.deconv_alpha).item()
        act_idx = torch.argmax(self.act_alpha).item()
        print("Pruning - Deconv idx:", deconv_idx, "DeAct idx:", act_idx)

        selected_deconv = self.deconv_ops[deconv_idx]
        self.deconv = nn.Sequential(*list(selected_deconv.children()))

        self.activation = self.activations[act_idx]

        del self.deconv_ops
        del self.activations
        del self.deconv_alpha
        del self.act_alpha
        del self.deconv_selection_count
        del self.deact_selection_count

        self.forward = self.pruned_forward

    def pruned_forward(self, x: Tensor) -> Tensor:
        x = self.deconv(x)
        x = self.activation(x)
        return x


class commonDeconv_operation(nn.Module):
    def __init__(self, in_channels, out_channels, tau=1.0):
        super(commonDeconv_operation, self).__init__()

        self.tau = tau
        self.deconv = DifferentiableDeconvBlock(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=2,
            padding=padding,
            output_padding=1,
            tau=self.tau
        )

    def forward(self, x):
        return self.deconv(x)


class DifferentiableDownsampleBlock(nn.Module):
    def __init__(self, in_channels: int, scale_factor: int = 2, tau: float = 1.0):
        super().__init__()
        self.tau = tau
        self.scale_factor = scale_factor

        self.downsample_ops = nn.ModuleList([

            nn.Conv2d(in_channels, in_channels, kernel_size=3,
                          stride=scale_factor, padding=padding, groups=1),

            nn.MaxPool2d(kernel_size=scale_factor, stride=scale_factor),

            nn.AvgPool2d(kernel_size=scale_factor, stride=scale_factor),

        ])

        self.activations = nn.ModuleList([
            nn.GELU(),
            nn.LeakyReLU(),
            nn.SiLU(),
            nn.ReLU(inplace=True),
        ])

        self.down_alpha = nn.Parameter(torch.randn(len(self.downsample_ops)) * 0.05, requires_grad=True)
        self.act_alpha = nn.Parameter(torch.randn(len(self.activations)) * 0.05, requires_grad=True)

        self.register_buffer('down_selection_count', torch.zeros(len(self.downsample_ops)))
        self.register_buffer('downact_selection_count', torch.zeros(len(self.activations)))

        self.down_idx = None
        self.activation_idx = None

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            down_weights = F.gumbel_softmax(self.down_alpha, tau=self.tau, hard=True)
            self.down_idx = torch.argmax(down_weights)

            act_weights = F.gumbel_softmax(self.act_alpha, tau=self.tau, hard=True)
            self.activation_idx = torch.argmax(act_weights)

        else:
            self.down_idx = torch.argmax(self.down_alpha)
            self.activation_idx = torch.argmax(self.act_alpha)

        if self.training:
            self.down_selection_count[self.down_idx] += 1
            self.downact_selection_count[self.activation_idx] += 1

        down_op = self.downsample_ops[self.down_idx]
        out = down_op(x)

        act_func = self.activations[self.activation_idx]
        out = act_func(out)

        return out

    def regularization_loss(self):

        down_probs = F.softmax(self.down_alpha, dim=0)
        down_entropy = -torch.sum(down_probs * torch.log(down_probs + 1e-9))

        down_act_probs = F.softmax(self.act_alpha, dim=0)
        down_act_entropy = -torch.sum(down_act_probs * torch.log(down_act_probs + 1e-9))

        return 0.1 * (down_entropy + down_act_entropy)

    def prune_unused_ops(self):

        down_idx = torch.argmax(self.down_alpha).item()
        act_idx = torch.argmax(self.act_alpha).item()
        print("Pruning - Downsample idx:", down_idx, "DownAct idx:", act_idx)

        self.downsample = self.downsample_ops[down_idx]
        self.activation = self.activations[act_idx]

        del self.downsample_ops
        del self.activations
        del self.down_alpha
        del self.act_alpha
        del self.down_selection_count
        del self.downact_selection_count

        self.forward = self.pruned_forward

    def pruned_forward(self, x: Tensor) -> Tensor:

        out  = self.downsample(x)
        out = self.activation(out)
        return out


class Shuttle_Encoder(nn.Module):
    def __init__(self, Minchnum, in_channels=2, tau=1.0):
        super(Shuttle_Encoder, self).__init__()
        self.tau = tau
        # level 1 : 512*256
        # 512*256*in_channels -> 512*256*minchnum
        self.conv1_1 = commonconv_operation(in_channels=in_channels, out_channels=Minchnum, tau=self.tau)
        # 512*256*Minchnum -> 512*256*Minchnum
        self.conv1_2 = commonconv_operation(in_channels=Minchnum, out_channels=Minchnum, tau=self.tau)

        # level 2 : 256*128
        # 256*128*X->256*128*Minchnum
        self.conv2_0 = commonconv_operation(in_channels=in_channels, out_channels=Minchnum, tau=self.tau)
        # 256*128*(2Minchnum) -> 256*128*(2Minchnum)
        self.conv2_2 = commonconv_operation(in_channels=2*Minchnum, out_channels=2*Minchnum, tau=self.tau)

        # level 3 : 128*64
        # 128*64*in_channels -> 128*64*(2Minchnum)
        self.conv3_0 = commonconv_operation(in_channels=in_channels, out_channels=2*Minchnum, tau=self.tau)
        # 128*64*(4Minchnum) -> 128*64*(4Minchnum)
        self.conv3_2 = commonconv_operation(in_channels=4*Minchnum, out_channels=4*Minchnum, tau=self.tau)

        # level 4: 64*32
        # 64*32*in_channels -> 64*32*(4Minchnum)
        self.conv4_0 = commonconv_operation(in_channels=in_channels, out_channels=4*Minchnum, tau=self.tau)
        # 64*32*(8Minchnum) -> 64*32*(8Minchnum)
        self.conv4_2 = commonconv_operation(in_channels=8*Minchnum, out_channels=8*Minchnum, tau=self.tau)

        # level 5 : 32*16
        # 32*16*in_channels -> 32*16*(8Minchnum)
        self.conv5_0 = commonconv_operation(in_channels=in_channels, out_channels=8*Minchnum, tau=self.tau)
        # 32*16*(16Minchnum) -> 32*16*(16Minchnum)
        self.conv5_2 = commonconv_operation(in_channels=16*Minchnum, out_channels=16*Minchnum, tau=self.tau)

        # level 6 : 16*8
        # 16*8*in_channels -> 16*8*(16Minchnum)
        self.conv6_0 = commonconv_operation(in_channels=in_channels, out_channels=16*Minchnum, tau=self.tau)
        # 16*8*(32Minchnum) -> 16*8*(32Minchnum)
        self.conv6_2 = commonconv_operation(in_channels=32*Minchnum, out_channels=32*Minchnum, tau=self.tau)

        self.down1 = DifferentiableDownsampleBlock(Minchnum, scale_factor=2, tau=self.tau)
        self.down2 = DifferentiableDownsampleBlock(2 * Minchnum, scale_factor=2, tau=self.tau)
        self.down3 = DifferentiableDownsampleBlock(4 * Minchnum, scale_factor=2, tau=self.tau)
        self.down4 = DifferentiableDownsampleBlock(8 * Minchnum, scale_factor=2, tau=self.tau)
        self.down5 = DifferentiableDownsampleBlock(16 * Minchnum, scale_factor=2, tau=self.tau)

    def forward(self, Base1, Base2, Base3, Base4, Base5, Base6):
        # level 1
        conv1_1 = self.conv1_1(Base1)                               # 512*256*in_channels -> 512*256*minchnum
        conv1_2 = self.conv1_2(conv1_1)                             # 512*256*Minchnum -> 512*256*Minchnum

        # level 2
        pool2 = self.down1(conv1_2)      # 512*256*minchnum -> 256*128*minchnum
        conv2_0 = self.conv2_0(Base2)                               # 256*128*minchnum -> 256*128*minchcnum
        conv2_1 = torch.cat((conv2_0, pool2), dim=1)         # 256*128*minchnum+minchnum = 256*128*(2minchnum)
        conv2_2 = self.conv2_2(conv2_1)                             # 256*128*(2Minchnum) -> 256*128*(2Minchnum)

        # level 3
        pool3 =  self.down2(conv2_2)               # 256*128*(2Minchnum) -> 128*64*(2Minchnum)
        conv3_0 = self.conv3_0(Base3)                               # 128*64*in_channels -> 128*64*(2Minchnum)
        conv3_1 = torch.cat((conv3_0, pool3), dim=1)         # 128*64*(2Minchnum+2minchnum) = 128*64*(4Minchnum)
        conv3_2 = self.conv3_2(conv3_1)                             # 128*64*(4Minchnum) -> 128*64*(4Minchnum)

        # level 4
        pool4 = self.down3(conv3_2)                # 128*64*(4Minchnum) -> 64*32*(4Minchnum)
        conv4_0 = self.conv4_0(Base4)                               # 64*32*in_channels -> 64*32*(4Minchnum)
        conv4_1 = torch.cat((conv4_0, pool4), dim=1)        # 64*32*(4Minchnum+4minchnum) = 64*32*(8Minchnum)
        conv4_2 = self.conv4_2(conv4_1)                             # 64*32*(8Minchnum) -> 64*32*(8Minchnum)

        # level 5
        pool5 =  self.down4(conv4_2)      # 64*32*(8Minchnum) -> 32*16*(8Minchnum)
        conv5_0 = self.conv5_0(Base5)                               # 32*16*in_channels -> 32*16*(8Minchnum)
        conv5_1 = torch.cat((conv5_0, pool5), dim=1)         # 32*16*(8Minchnum+8minchnum) = 32*16*(16Minchnum)
        conv5_2 = self.conv5_2(conv5_1)                             # 32*16*(16Minchnum) -> 32*16*(16Minchnum)

        # level 6
        pool6 =  self.down5(conv5_2)      # 32*16*(16Minchnum) -> 16*8*(16Minchnum)
        conv6_0 = self.conv6_0(Base6)                               # 16*8*in_channels -> 16*8*(16Minchnum)
        conv6_1 = torch.cat((conv6_0,pool6), dim=1)         #16*8*(16Minchnum+16minchnum) = 16*8*(32Minchnum)
        conv6_2 = self.conv6_2(conv6_1)                             # 16*8*(32Minchnum) -> 16*8*(32Minchnum)

        # return
        return conv1_2, conv2_2, conv3_2, conv4_2, conv5_2, conv6_2


class Shuttle_Encoder_n(nn.Module):
    def __init__(self, Minchnum, tau=1.0):
        super(Shuttle_Encoder_n, self).__init__()
        self.tau = tau
        # level 1 : 512*256
        # 512*256*in_channels -> 512*256*minchnum
        self.conv1_1 = commonconv_operation(in_channels=Minchnum, out_channels=Minchnum, tau=self.tau)
        # 512*256*Minchnum -> 512*256*Minchnum
        self.conv1_2 = commonconv_operation(in_channels=Minchnum, out_channels=Minchnum, tau=self.tau)


        # level 2 : 256*128
        # 256*128*X->256*128*Minchnum
        self.conv2_0 = commonconv_operation(in_channels=Minchnum, out_channels=Minchnum, tau=self.tau)
        # 256*128*(2Minchnum) -> 256*128*(2Minchnum)
        self.conv2_2 = commonconv_operation(in_channels=2*Minchnum, out_channels=2*Minchnum, tau=self.tau)

        # level 3 : 128*64
        # 128*64*in_channels -> 128*64*(2Minchnum)
        self.conv3_0 = commonconv_operation(in_channels=2*Minchnum, out_channels=2*Minchnum, tau=self.tau)
        # 128*64*(4Minchnum) -> 128*64*(4Minchnum)
        self.conv3_2 = commonconv_operation(in_channels=4*Minchnum, out_channels=4*Minchnum, tau=self.tau)

        # level 4: 64*32
        # 64*32*in_channels -> 64*32*(4Minchnum)
        self.conv4_0 = commonconv_operation(in_channels=4*Minchnum, out_channels=4*Minchnum, tau=self.tau)
        # 64*32*(8Minchnum) -> 64*32*(8Minchnum)
        self.conv4_2 = commonconv_operation(in_channels=8*Minchnum, out_channels=8*Minchnum, tau=self.tau)

        # level 5 : 32*16
        # 32*16*in_channels -> 32*16*(8Minchnum)
        self.conv5_0 = commonconv_operation(in_channels=8*Minchnum, out_channels=8*Minchnum, tau=self.tau)
        # 32*16*(16Minchnum) -> 32*16*(16Minchnum)
        self.conv5_2 = commonconv_operation(in_channels=16*Minchnum, out_channels=16*Minchnum, tau=self.tau)

        # level 6 : 16*8
        # 16*8*in_channels -> 16*8*(16Minchnum)
        self.conv6_0 = commonconv_operation(in_channels=16*Minchnum, out_channels=16*Minchnum, tau=self.tau)
        # 16*8*(32Minchnum) -> 16*8*(32Minchnum)
        self.conv6_2 = commonconv_operation(in_channels=32*Minchnum, out_channels=32*Minchnum, tau=self.tau)

        self.down1 = DifferentiableDownsampleBlock(Minchnum, scale_factor=2, tau=self.tau)
        self.down2 = DifferentiableDownsampleBlock(2 * Minchnum, scale_factor=2, tau=self.tau)
        self.down3 = DifferentiableDownsampleBlock(4 * Minchnum, scale_factor=2, tau=self.tau)
        self.down4 = DifferentiableDownsampleBlock(8 * Minchnum, scale_factor=2, tau=self.tau)
        self.down5 = DifferentiableDownsampleBlock(16 * Minchnum, scale_factor=2, tau=self.tau)

    def forward(self, Base1, Base2, Base3, Base4, Base5, Base6):
        # level 1
        conv1_1 = self.conv1_1(Base1)                               # 512*256*in_channels -> 512*256*minchnum
        conv1_2 = self.conv1_2(conv1_1)                             # 512*256*Minchnum -> 512*256*Minchnum

        # level 2
        pool2 = self.down1(conv1_2)      # 512*256*minchnum -> 256*128*minchnum
        conv2_0 = self.conv2_0(Base2)                               # 256*128*minchnum -> 256*128*minchcnum
        conv2_1 = torch.cat((conv2_0, pool2), dim=1)         # 256*128*minchnum+minchnum = 256*128*(2minchnum)
        conv2_2 = self.conv2_2(conv2_1)                             # 256*128*(2Minchnum) -> 256*128*(2Minchnum)

        # level 3
        pool3 = self.down2(conv2_2)               # 256*128*(2Minchnum) -> 128*64*(2Minchnum)
        conv3_0 = self.conv3_0(Base3)                               # 128*64*in_channels -> 128*64*(2Minchnum)
        conv3_1 = torch.cat((conv3_0, pool3), dim=1)         # 128*64*(2Minchnum+2minchnum) = 128*64*(4Minchnum)
        conv3_2 = self.conv3_2(conv3_1)                             # 128*64*(4Minchnum) -> 128*64*(4Minchnum)

        # level 4
        pool4 = self.down3(conv3_2)                # 128*64*(4Minchnum) -> 64*32*(4Minchnum)
        conv4_0 = self.conv4_0(Base4)                               # 64*32*in_channels -> 64*32*(4Minchnum)
        conv4_1 = torch.cat((conv4_0, pool4), dim=1)        # 64*32*(4Minchnum+4minchnum) = 64*32*(8Minchnum)
        conv4_2 = self.conv4_2(conv4_1)                             # 64*32*(8Minchnum) -> 64*32*(8Minchnum)

        # level 5
        pool5 = self.down4(conv4_2)      # 64*32*(8Minchnum) -> 32*16*(8Minchnum)
        conv5_0 = self.conv5_0(Base5)                               # 32*16*in_channels -> 32*16*(8Minchnum)
        conv5_1 = torch.cat((conv5_0, pool5), dim=1)         # 32*16*(8Minchnum+8minchnum) = 32*16*(16Minchnum)
        conv5_2 = self.conv5_2(conv5_1)                             # 32*16*(16Minchnum) -> 32*16*(16Minchnum)

        # level 6
        pool6 = self.down5(conv5_2)      # 32*16*(16Minchnum) -> 16*8*(16Minchnum)
        conv6_0 = self.conv6_0(Base6)                               # 16*8*in_channels -> 16*8*(16Minchnum)
        conv6_1 = torch.cat((conv6_0,pool6), dim=1)         #16*8*(16Minchnum+16minchnum) = 16*8*(32Minchnum)
        conv6_2 = self.conv6_2(conv6_1)                             # 16*8*(32Minchnum) -> 16*8*(32Minchnum)

        # return
        return conv1_2, conv2_2, conv3_2, conv4_2, conv5_2, conv6_2


class Shuttle_Decoder(nn.Module):
    def __init__(self, Minchnum, tau=1.0):
        super(Shuttle_Decoder, self).__init__()
        self.tau = tau
        # level 6 : 16*8
        # 16*8*(32minchnum) -> 16*8*(32minchnum)
        self.conv6_1 = commonconv_operation(in_channels=32*Minchnum, out_channels=32*Minchnum, tau=self.tau)
        # 16*8*(32minchnum) -> 16*8*(16minchnum)
        self.conv6_2 = commonconv_operation(in_channels=32*Minchnum, out_channels=16*Minchnum, tau=self.tau)

        # level 5 : 32*16
        # 16*8*(16minchnum) -> 32*16*(16minchnum)
        self.Decode5 = commonDeconv_operation(in_channels=16*Minchnum, out_channels=16*Minchnum, tau=self.tau)
        # 32*16*(16minchnum) -> 32*16*(16minchnum)
        self.conv5_0 = commonconv_operation(in_channels=16*Minchnum, out_channels=16*Minchnum, tau=self.tau)
        # 32*16*(32minchnum) -> 32*16*(8minchnum)
        self.conv5_2 = commonconv_operation(in_channels=32*Minchnum, out_channels=8*Minchnum, tau=self.tau)

        # level 4 : 64*32
        # 32*16*(8minchnum) -> 64*32*(8minchnum)
        self.Decode4 = commonDeconv_operation(in_channels=8*Minchnum, out_channels=8*Minchnum, tau=self.tau)
        # 64*32*(8minchnum) -> 64*32*(8minchnum)
        self.conv4_0 = commonconv_operation(in_channels=8*Minchnum, out_channels=8*Minchnum, tau=self.tau)
        # 64*32*(16minchnum) -> 64*32*(4minchnum)
        self.conv4_2 = commonconv_operation(in_channels=16*Minchnum, out_channels=4*Minchnum, tau=self.tau)

        # level 3 : 128*64
        # 64*32*(4minchnum) -> 128*64*(4minchnum)
        self.Decode3 = commonDeconv_operation(in_channels=4*Minchnum, out_channels=4*Minchnum, tau=self.tau)
        # 128*64*(4minchnum) -> 128*64*(4minchnum)
        self.conv3_0 = commonconv_operation(in_channels=4*Minchnum, out_channels=4*Minchnum, tau=self.tau)
        # 128*64*(8minchnum) -> 128*64*(2minchnum)
        self.conv3_2 = commonconv_operation(in_channels=8*Minchnum, out_channels=2*Minchnum, tau=self.tau)

        # level 2 : 256*128
        # 128*64*(2minchnum) -> 256*128*(2minchnum)
        self.Decode2 = commonDeconv_operation(in_channels=2*Minchnum, out_channels=2*Minchnum, tau=self.tau)
        # 256*128*(2minchnum)-> 256*128*(2minchnum)
        self.conv2_0 = commonconv_operation(in_channels=2*Minchnum, out_channels=2*Minchnum, tau=self.tau)
        # 256*128*(4minchnum)-> 256*128*minchnum
        self.conv2_2 = commonconv_operation(in_channels=4*Minchnum, out_channels=Minchnum, tau=self.tau)

        # level 1 : 512*256
        # 256*128*minchnum-> 512*256*minchnum
        self.Decode1 = commonDeconv_operation(in_channels=Minchnum, out_channels=Minchnum, tau=self.tau)
        # 512*256*minchnum-> 512*256*minchnum
        self.conv1_0 = commonconv_operation(in_channels=Minchnum, out_channels=Minchnum, tau=self.tau)
        # 512*256*(2minchnum)-> 512*256*minchnum
        self.conv1_2 = commonconv_operation(in_channels=2*Minchnum, out_channels=Minchnum, tau=self.tau)


    def forward(self, Base1, Base2, Base3, Base4, Base5, Base6):
        # level 6
        conv6_1 = self.conv6_1(Base6)          # 16*8*(32minchnum) -> 16*8*(32minchnum)
        conv6_2 = self.conv6_2(conv6_1)        # 16*8*(32minchnum) -> 16*8*(16minchnum)

        # level 5
        Decode5 = self.Decode5(conv6_2)        # 16*8*(32minchnum) -> 32*16*(16minchnum)
        conv5_0 = self.conv5_0(Base5)          # 32*16*(16minchnum) -> 32*16*(16minchnum)
        conv5_1 = torch.cat((conv5_0, Decode5), dim=1)  # 32*16*(16minchnum+16minchnum) = 32*16*(32minchnum)
        conv5_2 = self.conv5_2(conv5_1)        # 32*16*(32minchnum) -> 32*16*(8minchnum)

        # level 4
        Decode4 = self.Decode4(conv5_2)        # 32*16*(8minchnum) -> 64*32*(8minchnum)
        conv4_0 = self.conv4_0(Base4)          # 64*32*(8minchnum) -> 64*32*(8minchnum)
        conv4_1 = torch.cat((conv4_0, Decode4), dim=1)     # 32*16*(8minchnum+8minchnum) -> 64*32*(16minchnum)
        conv4_2 = self.conv4_2(conv4_1)        # 64*32*(16minchnum) -> 64*32*(4minchnum)

        # level 3
        Decode3 = self.Decode3(conv4_2)      # 64*32*(4minchnum) -> 128*64*(4minchnum)
        conv3_0 = self.conv3_0(Base3)        # 128*64*(4minchnum) -> 128*64*(4minchnum)
        conv3_1 = torch.cat((conv3_0, Decode3), dim=1)   # 128*64*(4minchnum+4minchnum) = 128*64*(8minchnum)
        conv3_2 = self.conv3_2(conv3_1)      # 128*64*(8minchnum)-> 128*64*(2minchnum)

        # level 2
        Decode2 = self.Decode2(conv3_2)      # 128*64*(2minchnum) -> 256*128*(2minchnum)
        conv2_0 = self.conv2_0(Base2)        # 256*128*(2minchnum) -> 256*128*(2minchnum)
        conv2_1 = torch.cat((conv2_0, Decode2), dim=1)  # 256*128*(2minchnum+2minchnum) = 256*128*(4minchnum)
        conv2_2 = self.conv2_2(conv2_1)      # 256*128*(4minchnum) -> 256*128*(minchnum)

        # level 1
        Decode1 = self.Decode1(conv2_2)       # 256*128*(minchnum)-> 512*256*(minchnum)
        conv1_0 = self.conv1_0(Base1)         # 512*256*(minchnum) -> 512*256*(minchnum)
        conv1_1 = torch.cat((conv1_0, Decode1), dim=1) #512*256*(minchnum + minchnum) = 512*256*(2minchnum)
        conv1_2 = self.conv1_2(conv1_1)       # 512*256*(2minchnum) -> 512*256*(minchnum)

        # return
        return conv1_2, conv2_2, conv3_2, conv4_2, conv5_2, conv6_2


class Shuttle_Pair(nn.Module):
    def __init__(self, Minchnum, in_channels=2, tau=1.0):
        super(Shuttle_Pair, self).__init__()

        self.tau = tau
        self.encoder = Shuttle_Encoder(Minchnum, in_channels=in_channels, tau=self.tau)
        self.decoder = Shuttle_Decoder(Minchnum, tau=self.tau)

    def forward(self,Base1, Base2, Base3, Base4, Base5, Base6):
        Encoder1, Encoder2, Encoder3, Encoder4, Encoder5, Encoder6 = self.encoder(Base1, Base2, Base3, Base4,
                                                                                  Base5, Base6)
        Decode1, Decode2, Decode3, Decode4, Decode5, Decode6 = self.decoder(Encoder1, Encoder2, Encoder3,
                                                                            Encoder4, Encoder5, Encoder6)
        return Decode1, Decode2, Decode3, Decode4, Decode5, Decode6


class shuttle_pair_n(nn.Module):
    def __init__(self, Minchnum, tau=5.0):
        super(shuttle_pair_n, self).__init__()
        self.tau = tau
        self.encoder_n = Shuttle_Encoder_n(Minchnum, tau=self.tau)
        self.decoder = Shuttle_Decoder(Minchnum, tau=self.tau)

    def forward(self,Base1, Base2, Base3, Base4, Base5, Base6):
        Encoder1, Encoder2, Encoder3, Encoder4, Encoder5, Encoder6 = self.encoder_n(Base1, Base2, Base3, Base4,
                                                                                  Base5, Base6)
        Decode1, Decode2, Decode3, Decode4, Decode5, Decode6 = self.decoder(Encoder1, Encoder2, Encoder3,
                                                                            Encoder4, Encoder5, Encoder6)
        return Decode1, Decode2, Decode3, Decode4, Decode5, Decode6



class DifferentiableMemoryGate(nn.Module):
    def __init__(self, tau=1.0):
        super(DifferentiableMemoryGate, self).__init__()
        self.tau = tau

        self.gate_ops = nn.ModuleList([
            self._create_sigmoid_gate(),

            self._create_conv_gate(),

            self._create_channel_attention_gate(),
        ])

        self.gate_alpha = nn.Parameter(torch.randn(len(self.gate_ops)) * 0.05, requires_grad=True)

        self.register_buffer('gate_selection_count', torch.zeros(len(self.gate_ops)))

        self.gate_idx = None

    def _create_sigmoid_gate(self):

        class SigmoidGate(nn.Module):
            def __init__(self):
                super(SigmoidGate, self).__init__()
                self.weight = nn.Parameter(self.truncated_normal(mean=0.0, stddev=0.05, size=(1,)), requires_grad=True)

            def truncated_normal(self, mean=0.0, stddev=0.05, size=(1,), trunc=2.0):
                """
                Generate values from a truncated normal distribution
                mean: Mean of the distribution
                stddev: Standard deviation of the distribution
                size: Shape of the output tensor
                trunc: How many standard deviations to truncate
                """
                tensor = torch.randn(size) * stddev + mean
                while True:
                    mask = (tensor < mean - trunc * stddev) | (tensor > mean + trunc * stddev)
                    if not mask.any():
                        break
                    tensor[mask] = torch.randn(mask.sum()) * stddev + mean
                return tensor

            def forward(self, memory, current):
                return current + memory * torch.sigmoid(self.weight)

        return SigmoidGate()

    def _create_conv_gate(self):

        class ConvGate(nn.Module):
            def __init__(self):
                super(ConvGate, self).__init__()
                self.conv = nn.Sequential(
                    nn.Conv2d(1, 1, kernel_size=1),
                    nn.Sigmoid()
                )

            def forward(self, memory, current):

                weights = self.conv((memory).mean(dim=1, keepdim=True))

                return current + memory * weights

        return ConvGate()

    def _create_channel_attention_gate(self):

        class ChannelAttentionGate(nn.Module):
            def __init__(self):
                super(ChannelAttentionGate, self).__init__()
                self.avg_pool = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Sequential(
                    nn.Linear(1, 1),
                    nn.Sigmoid()
                )

            def forward(self, memory, current):

                b, c, _, _ = memory.size()
                channel_weights = self.avg_pool(memory).view(b, c, 1, 1)
                channel_weights = self.fc(channel_weights)

                return current + memory * channel_weights

        return ChannelAttentionGate()

    def forward(self, memory, current):

        if self.training:
            gate_weights = F.gumbel_softmax(self.gate_alpha, tau=self.tau, hard=True)
            self.gate_idx = torch.argmax(gate_weights)
        else:
            self.gate_idx = torch.argmax(self.gate_alpha)

        if self.training:
            self.gate_selection_count[self.gate_idx] += 1

        gate_op = self.gate_ops[self.gate_idx]
        return gate_op(memory, current)

    def regularization_loss(self):

        gate_probs = F.softmax(self.gate_alpha, dim=0)
        gate_entropy = -torch.sum(gate_probs * torch.log(gate_probs + 1e-9))

        return 0.1 * gate_entropy

    def prune_unused_ops(self):

        gate_idx = torch.argmax(self.gate_alpha).item()
        print(f"Pruning - MemoryGate idx: {gate_idx}")

        self.gate = self.gate_ops[gate_idx]

        del self.gate_ops
        del self.gate_alpha
        del self.gate_selection_count

        self.forward = self.pruned_forward

    def pruned_forward(self, memory, current):

        return self.gate(memory, current)


class shutttle_MemGate(nn.Module):
    def __init__(self, tau=1.0):
        super(shutttle_MemGate, self).__init__()
        self.tau = tau

        self.memgate1 = DifferentiableMemoryGate(tau=self.tau)
        self.memgate2 = DifferentiableMemoryGate(tau=self.tau)
        self.memgate3 = DifferentiableMemoryGate(tau=self.tau)
        self.memgate4 = DifferentiableMemoryGate(tau=self.tau)
        self.memgate5 = DifferentiableMemoryGate(tau=self.tau)
        self.memgate6 = DifferentiableMemoryGate(tau=self.tau)

    def forward(self, A1, A2, A3, A4, A5, A6, B1, B2, B3, B4, B5, B6):

        D1 = self.memgate1(A1, B1)
        D2 = self.memgate2(A2, B2)
        D3 = self.memgate3(A3, B3)
        D4 = self.memgate4(A4, B4)
        D5 = self.memgate5(A5, B5)
        D6 = self.memgate6(A6, B6)

        return D1, D2, D3, D4, D5, D6


class HPNAS_Architecture(nn.Module):
    def __init__(self, min_ch=16, in_channels=2, num_classes=8, tau_init=1.0):
        super(HPNAS_Architecture, self).__init__()
        self.min_ch = min_ch
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.tau = tau_init
        self.tau_init = tau_init
        self.current_epoch = 1
        self.current_round_selected = 4
        self.exploration_epochs = 60

        self.register_buffer('round_performance', torch.zeros(5))
        self.register_buffer('current_epoch_selection_count', torch.zeros(5))
        self.register_buffer('current_epoch_loss_sum', torch.zeros(5))

        self.round_alpha = nn.Parameter(torch.zeros(5), requires_grad=True)
        self.optimal_round = 6

        self.register_buffer('global_conv_selection_count', torch.zeros(2))
        self.register_buffer('global_act_selection_count', torch.zeros(4))

        self.register_buffer('global_deconv_selection_count', torch.zeros(2))
        self.register_buffer('global_act_deconv_selection_count', torch.zeros(4))

        self.register_buffer('global_down_selection_count', torch.zeros(3))
        self.register_buffer('global_down_act_selection_count', torch.zeros(4))

        self.register_buffer('global_gate_selection_count', torch.zeros(3))

        # Averagepooling2D
        self.input_l2 = DifferentiableDownsampleBlock(self.in_channels, scale_factor=2, tau=self.tau)
        self.input_l3 = DifferentiableDownsampleBlock(self.in_channels, scale_factor=2, tau=self.tau)
        self.input_l4 = DifferentiableDownsampleBlock(self.in_channels, scale_factor=2, tau=self.tau)
        self.input_l5 = DifferentiableDownsampleBlock(self.in_channels, scale_factor=2, tau=self.tau)
        self.input_l6 = DifferentiableDownsampleBlock(self.in_channels, scale_factor=2, tau=self.tau)

        # round 1
        self.shuttle_pair_1 = Shuttle_Pair(self.min_ch, in_channels=self.in_channels, tau=self.tau)

        # round 2
        self.shuttle_pair_2 = shuttle_pair_n(self.min_ch, tau=self.tau)
        self.memgate2 = shutttle_MemGate(tau=self.tau)

        # round 3
        self.shuttle_pair_3 = shuttle_pair_n(self.min_ch, tau=self.tau)
        self.memgate3 = shutttle_MemGate(tau=self.tau)

        # round 4
        self.shuttle_pair_4 = shuttle_pair_n(self.min_ch, tau=self.tau)
        self.memgate4 = shutttle_MemGate(tau=self.tau)

        # round 5
        self.shuttle_pair_5 = shuttle_pair_n(self.min_ch, tau=self.tau)
        self.memgate5 = shutttle_MemGate(tau=self.tau)

        # round 6
        self.shuttle_pair_6 = shuttle_pair_n(self.min_ch, tau=self.tau)
        self.memgate6 = shutttle_MemGate(tau=self.tau)

        self.final_conv = nn.Conv2d(in_channels=min_ch, out_channels=self.num_classes, kernel_size=(3, 3), padding=(1, 1))

    def set_tau(self, tau):

        self.tau = tau
        for module in self.modules():
            if hasattr(module, 'tau'):
                module.tau = tau

    def architecture_regularization_loss(self):

        reg_loss = 0.0
        for module in self.modules():
            if isinstance(module, (DifferentiableConvBlock, DifferentiableDeconvBlock, DifferentiableDownsampleBlock, DifferentiableMemoryGate)):
                reg_loss += module.regularization_loss()

        if self.current_epoch > self.exploration_epochs:

            round_probs = F.softmax(self.round_alpha, dim=0)

            performance_guidance = -torch.sum(round_probs * self.round_performance)
            reg_loss += 0.2 * performance_guidance

            round_entropy = -torch.sum(round_probs * torch.log(round_probs + 1e-9))
            reg_loss += 0.1 * round_entropy

        return reg_loss

    def prune_model(self):

        alpha_probs = F.softmax(self.round_alpha, dim=0)
        self.optimal_round = torch.argmax(alpha_probs).item() + 2
        print(f"Pruning - Optimal round number: {self.optimal_round}")

        for module in self.modules():
            if isinstance(module, (DifferentiableConvBlock, DifferentiableDeconvBlock, DifferentiableDownsampleBlock, DifferentiableMemoryGate)):
                module.prune_unused_ops()

        self.forward = self.pruned_forward

    def set_epoch(self, epoch):

        self.current_epoch = epoch

    def reset_selection_counters(self):

        for module in self.modules():
            if isinstance(module, (DifferentiableConvBlock, DifferentiableDeconvBlock, DifferentiableDownsampleBlock, DifferentiableMemoryGate)):
                if hasattr(module, 'conv_selection_count'):
                    module.conv_selection_count.zero_()
                if hasattr(module, 'deconv_selection_count'):
                    module.deconv_selection_count.zero_()
                if hasattr(module, 'act_selection_count'):
                    module.act_selection_count.zero_()
                if hasattr(module, 'deact_selection_count'):
                    module.deact_selection_count.zero_()
                if hasattr(module, 'down_selection_count'):
                    module.down_selection_count.zero_()
                if hasattr(module, 'downact_selection_count'):
                    module.downact_selection_count.zero_()
                if hasattr(module, 'gate_selection_count'):
                    module.gate_selection_count.zero_()

        self.global_conv_selection_count.zero_()
        self.global_deconv_selection_count.zero_()
        self.global_act_selection_count.zero_()
        self.global_act_deconv_selection_count.zero_()
        self.global_down_selection_count.zero_()
        self.global_down_act_selection_count.zero_()
        self.global_gate_selection_count.zero_()

        self.current_epoch_selection_count.zero_()
        self.current_epoch_loss_sum.zero_()

        for i in range(5):
            if self.current_epoch_selection_count[i] > 0:

                avg_loss = self.current_epoch_loss_sum[i] / (self.current_epoch_selection_count[i] + 1e-9)

                performance_score = 1.0 - avg_loss

                alpha = 0.3
                self.round_performance[i] = (1 - alpha) * self.round_performance[i] + alpha * performance_score

    def update_round_performance(self, loss):

        if not self.training:
            return

        self.current_epoch_selection_count[self.current_round_selected] += 1
        self.current_epoch_loss_sum[self.current_round_selected] += loss.item()

    def update_global_selection(self):

        for module in self.modules():
            if isinstance(module, DifferentiableConvBlock):

                self.global_conv_selection_count += module.conv_selection_count

                self.global_act_selection_count += module.act_selection_count

            if isinstance(module, DifferentiableDeconvBlock):

                self.global_deconv_selection_count += module.deconv_selection_count

                self.global_act_deconv_selection_count += module.deact_selection_count

            if isinstance(module, DifferentiableDownsampleBlock):

                self.global_down_selection_count += module.down_selection_count

                self.global_down_act_selection_count += module.downact_selection_count

            if isinstance(module, DifferentiableMemoryGate):

                self.global_gate_selection_count += module.gate_selection_count

    def forward(self, input):

        input_L2 = self.input_l2(input)
        input_L3 = self.input_l3(input_L2)
        input_L4 = self.input_l4(input_L3)
        input_L5 = self.input_l5(input_L4)
        input_L6 = self.input_l6(input_L5)

        # round 1
        D1_1, D1_2, D1_3, D1_4, D1_5, D1_6 = self.shuttle_pair_1(input, input_L2, input_L3, input_L4, input_L5,
                                                                 input_L6)
        current_D = [D1_1, D1_2, D1_3, D1_4, D1_5, D1_6]

        round_logits = []

        # round 2
        D2_1, D2_2, D2_3, D2_4, D2_5, D2_6 = self.shuttle_pair_2(*current_D)
        DM2_1, DM2_2, DM2_3, DM2_4, DM2_5, DM2_6 = self.memgate2(*current_D, D2_1, D2_2, D2_3, D2_4, D2_5, D2_6)
        current_D = [DM2_1, DM2_2, DM2_3, DM2_4, DM2_5, DM2_6]
        logits_2 = self.final_conv(DM2_1)
        round_logits.append(logits_2)

        # round 3
        D3_1, D3_2, D3_3, D3_4, D3_5, D3_6 = self.shuttle_pair_3(*current_D)
        DM3_1, DM3_2, DM3_3, DM3_4, DM3_5, DM3_6 = self.memgate3(*current_D, D3_1, D3_2, D3_3, D3_4, D3_5, D3_6)
        current_D = [DM3_1, DM3_2, DM3_3, DM3_4, DM3_5, DM3_6]
        logits_3 = self.final_conv(DM3_1)
        round_logits.append(logits_3)

        # round 4
        D4_1, D4_2, D4_3, D4_4, D4_5, D4_6 = self.shuttle_pair_4(*current_D)
        DM4_1, DM4_2, DM4_3, DM4_4, DM4_5, DM4_6 = self.memgate4(*current_D, D4_1, D4_2, D4_3, D4_4, D4_5, D4_6)
        current_D = [DM4_1, DM4_2, DM4_3, DM4_4, DM4_5, DM4_6]
        logits_4 = self.final_conv(DM4_1)
        round_logits.append(logits_4)

        # round 5
        D5_1, D5_2, D5_3, D5_4, D5_5, D5_6 = self.shuttle_pair_5(*current_D)
        DM5_1, DM5_2, DM5_3, DM5_4, DM5_5, DM5_6 = self.memgate5(*current_D, D5_1, D5_2, D5_3, D5_4, D5_5, D5_6)
        current_D = [DM5_1, DM5_2, DM5_3, DM5_4, DM5_5, DM5_6]
        logits_5 = self.final_conv(DM5_1)
        round_logits.append(logits_5)

        # round 6
        D6_1, D6_2, D6_3, D6_4, D6_5, D6_6 = self.shuttle_pair_6(*current_D)
        DM6_1, DM6_2, DM6_3, DM6_4, DM6_5, DM6_6 = self.memgate6(*current_D, D6_1, D6_2, D6_3, D6_4, D6_5, D6_6)
        logits_6 = self.final_conv(DM6_1)
        round_logits.append(logits_6)


        if self.training:
            if self.current_epoch <= self.exploration_epochs:
                performance_guidance_strength = (self.current_epoch - 1) / self.exploration_epochs
                alpha_probs = F.softmax(self.round_alpha, dim=0)

                if performance_guidance_strength == -1:

                    alpha_influence = 0.1
                    uniform_base = torch.ones_like(self.round_alpha) / len(self.round_alpha)
                    alpha_contribution = F.softmax(self.round_alpha, dim=0)
                    mixed_probs = (1 - alpha_influence) * uniform_base + alpha_influence * alpha_contribution
                else:
                    performance_scale = 1.0 + performance_guidance_strength
                    performance_probs = F.softmax(self.round_performance * performance_scale, dim=0)
                    mixed_probs = (0.5 * performance_probs + 0.5 * alpha_probs)

                output_weights = F.gumbel_softmax(mixed_probs, tau=self.tau, hard=True)
                self.current_round_selected = torch.argmax(output_weights.detach()).item()

            else:
                output_weights = F.gumbel_softmax(self.round_alpha, tau=self.tau, hard=True)
                self.current_round_selected = torch.argmax(output_weights).item()

        else:
            output_weights = torch.zeros_like(self.round_alpha)
            output_weights[self.current_round_selected] = 1.0

        final_logits = torch.zeros_like(round_logits[0])
        for i, weight in enumerate(output_weights):
            final_logits = final_logits + weight * round_logits[i]

        out_put = F.softmax(final_logits, dim=1)

        return out_put

    def pruned_forward(self, input):

        input_L2 = self.input_l2(input)
        input_L3 = self.input_l3(input_L2)
        input_L4 = self.input_l4(input_L3)
        input_L5 = self.input_l5(input_L4)
        input_L6 = self.input_l6(input_L5)

        # round 1
        D1_1, D1_2, D1_3, D1_4, D1_5, D1_6 = self.shuttle_pair_1(input, input_L2, input_L3, input_L4, input_L5,
                                                                 input_L6)
        current_D = [D1_1, D1_2, D1_3, D1_4, D1_5, D1_6]

        if self.optimal_round >= 2:
            D2_1, D2_2, D2_3, D2_4, D2_5, D2_6 = self.shuttle_pair_2(*current_D)
            DM2_1, DM2_2, DM2_3, DM2_4, DM2_5, DM2_6 = self.memgate2(*current_D, D2_1, D2_2, D2_3, D2_4, D2_5, D2_6)
            current_D = [DM2_1, DM2_2, DM2_3, DM2_4, DM2_5, DM2_6]

        if self.optimal_round >= 3:
            D3_1, D3_2, D3_3, D3_4, D3_5, D3_6 = self.shuttle_pair_3(*current_D)
            DM3_1, DM3_2, DM3_3, DM3_4, DM3_5, DM3_6 = self.memgate3(*current_D, D3_1, D3_2, D3_3, D3_4, D3_5, D3_6)
            current_D = [DM3_1, DM3_2, DM3_3, DM3_4, DM3_5, DM3_6]

        if self.optimal_round >= 4:
            D4_1, D4_2, D4_3, D4_4, D4_5, D4_6 = self.shuttle_pair_4(*current_D)
            DM4_1, DM4_2, DM4_3, DM4_4, DM4_5, DM4_6 = self.memgate4(*current_D, D4_1, D4_2, D4_3, D4_4, D4_5, D4_6)
            current_D = [DM4_1, DM4_2, DM4_3, DM4_4, DM4_5, DM4_6]

        if self.optimal_round >= 5:
            D5_1, D5_2, D5_3, D5_4, D5_5, D5_6 = self.shuttle_pair_5(*current_D)
            DM5_1, DM5_2, DM5_3, DM5_4, DM5_5, DM5_6 = self.memgate5(*current_D, D5_1, D5_2, D5_3, D5_4, D5_5, D5_6)
            current_D = [DM5_1, DM5_2, DM5_3, DM5_4, DM5_5, DM5_6]

        if self.optimal_round >= 6:
            D6_1, D6_2, D6_3, D6_4, D6_5, D6_6 = self.shuttle_pair_6(*current_D)
            DM6_1, DM6_2, DM6_3, DM6_4, DM6_5, DM6_6 = self.memgate6(*current_D, D6_1, D6_2, D6_3, D6_4, D6_5, D6_6)
            current_D = [DM6_1, DM6_2, DM6_3, DM6_4, DM6_5, DM6_6]

        out_put = self.final_conv(current_D[0])
        out_put = F.softmax(out_put, dim=1)

        return out_put



if __name__ == "__main__":
    batch_size = 2
    height = 256
    width = 512
    Num_Class = 9
    input_channels = 3
    device = torch.device("cuda")

    size = (input_channels,height,width)
    inputs = torch.randn(batch_size, input_channels, height, width).to(device)

    model_base_dir = "../files/EPNAS"
    model_path = os.path.join(os.path.join(model_base_dir, "IoU_best"), "model_best_epoch_45.pth")

    model = HPNAS_Architecture(min_ch=16, in_channels=input_channels, num_classes=Num_Class)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print('------------------Loaded the model--------------------')
    model.to(device)
    # model.prune_model()

    print("=" * 50)
    print(model)

    print("=" * 50)

    model.eval()
    with torch.no_grad():
        outputs = model(inputs)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dummy_input = torch.randn(1, input_channels, height, width).to(device)
    flops, params = profile(model.to(device), (dummy_input,), verbose=False)
    flops = flops
    flops, params = clever_format([flops, params], "%.3f")
    print('Total GFLOPS: %s' % (flops))
    print('Total params: %s' % (params))



