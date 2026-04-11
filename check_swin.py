import torch
import timm

def check_swin_v2_dim():
    model_name = 'swinv2_tiny_patch4_window7_224.ms_in1k'
    print(f"Checking model: {model_name}")
    try:
        model = timm.create_model(model_name, pretrained=False, num_classes=0)
        output = model(torch.randn(1, 3, 224, 224))
        print(f"Output shape: {output.shape}")
        print(f"Num features: {model.num_features}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    check_swin_v2_dim()
