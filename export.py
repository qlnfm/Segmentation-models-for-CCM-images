import torch
import segmentation_models_pytorch as smp


def export_to_onnx(model_path, onnx_path):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=1,
        classes=1,
    )

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    dummy_input = torch.randn(1, 1, 384, 384).to(device)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        opset_version=12,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        },
    )

    print("Export ONNX success:", onnx_path)


if __name__ == '__main__':
    Model = smp.Unet(
        encoder_name='resnet18',
        encoder_weights="imagenet",
        in_channels=1,
        classes=1,
    )
    export_to_onnx('./results/unet_resnet18.pth', 'ccm.onnx')

