# Segmentation models for CCM images

## Update Log
### 2026.3.7
The exported ONNX format supports inference at any resolution.

## Quickly Start
like `main.py`
```python
import os
from train import Trainer
import segmentation_models_pytorch as smp

models = {
    'unet': smp.Unet,
    'unetpp': smp.UnetPlusPlus,
    'deeplabv3p': smp.DeepLabV3Plus,
    'upernet': smp.UPerNet,
    'segformer': smp.Segformer,
}

encoders = [
    'resnet18',
    'dpn68',
    'vgg11',
    'densenet169',
    'mobileone_s4',
]

for model_name, model in models.items():
    for encoder in encoders:
        if f'{model_name}_{encoder}.txt' in os.listdir():
            continue
        print('Model:', model_name, 'Encoder:', encoder)
        try:
            trainer = Trainer(model, encoder)
            trainer.train('./data', save_path=f'{model_name}_{encoder}.pth')
        except Exception as e:
            print(e)
```

## Convert .pth to .onnx
Refer to export.py

## Use onnx to segment an CCM image
Refer to inference.py
