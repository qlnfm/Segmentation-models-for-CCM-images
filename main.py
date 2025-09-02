from train import Trainer
import segmentation_models_pytorch as smp

trainer = Trainer(smp.Unet, 'resnet18')
trainer.train('./data')

