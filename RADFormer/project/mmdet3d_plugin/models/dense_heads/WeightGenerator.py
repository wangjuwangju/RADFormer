import torch
import torch.nn as nn

class WeightGenerator(nn.Module):
    def __init__(self):
        super(WeightGenerator, self).__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding=1)
        # 定义批量归一化层
        self.bn = nn.BatchNorm2d(num_features=1)
        # Softmax层会在forward方法中使用
    
    def forward(self, x):
        # 应用卷积
        x = self.conv(x)
        # 应用BN
        x = self.bn(x)
        # 使用Softmax函数，沿维度1（通道维度）进行归一化
        weights = torch.softmax(x, dim=1)
        return weights

    


class BasicBlock2D(nn.Module):

    def __init__(self, in_channels, out_channels, **kwargs):
        """
        Initializes convolutional block
        Args:
            in_channels: int, Number of input channels
            out_channels: int, Number of output channels
            **kwargs: Dict, Extra arguments for nn.Conv2d
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Conv2d(in_channels=in_channels,
                              out_channels=out_channels,
                              **kwargs)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, features):
        """
        Applies convolutional block
        Args:
            features: (B, C_in, H, W), Input features
        Returns:
            x: (B, C_out, H, W), Output features
        """
        x = self.conv(features)
        x = self.bn(x)
        x = self.relu(x)
        return x