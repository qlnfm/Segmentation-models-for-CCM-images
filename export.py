import torch
import segmentation_models_pytorch as smp


def export_to_onnx(model_path: str, onnx_path: str):
    """
    Load the PyTorch model and export it in ONNX format.

    Args:
        model_path (str): The path of the PyTorch model's weight file (.pth).
        onnx_path (str): The saving path for the exported ONNX file.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    dummy_input = torch.randn(1, 1, 384, 384).to(device)

    # 3. 导出模型
    try:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,  # 导出模型的权重
            opset_version=11,  # ONNX 算子集版本，推荐使用 11 或更高
            do_constant_folding=True,  # 优化操作
            input_names=['input'],  # 输入张量的名称
            output_names=['output'],  # 输出张量的名称
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}  # 支持动态批处理大小
        )
        print(f"The model has been successfully exported to: {onnx_path}")

    except Exception as e:
        print(f"An error occurred while exporting the ONNX model: {e}")


if __name__ == '__main__':
    Model = smp.Unet(
        encoder_name='vgg11',
        encoder_weights="imagenet",
        in_channels=1,
        classes=1,
    )
    export_to_onnx('./results/unet_vgg11.pth', 'ccm.onnx')

