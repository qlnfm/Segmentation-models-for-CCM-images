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
            loss = trainer.train('./data', save_path=f'{model_name}_{encoder}.pth')
            with open(f'{model_name}_{encoder}.txt', 'w', encoding='utf-8') as file:
                file.write(str(loss))
        except Exception as e:
            print(e)


