import torch
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1

model = InceptionResnetV1(pretrained='vggface2').eval()

# Replace AdaptiveAvgPool2d with a fixed ReduceMean to avoid OpenCV DNN parsing errors on Conv/Pool
class FixedAvgPool(nn.Module):
    def forward(self, x):
        return x.mean([2, 3], keepdim=True)

model.avgpool_1a = FixedAvgPool()

dummy = torch.randn(1, 3, 160, 160)
torch.onnx.export(model, dummy, 'models/facenet.onnx', input_names=['input'], output_names=['output'], opset_version=12)
print("Done exporting facenet.onnx with FixedAvgPool")
