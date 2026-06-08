import torch.nn as nn
from torchvision import models

def get_model(model_name, num_classes, pretrained=True):
    if model_name == 'alexnet':
        model = models.alexnet(pretrained=pretrained)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'vgg16':
        model = models.vgg16(pretrained=pretrained)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'googlenet':
        model = models.googlenet(pretrained=pretrained, aux_logits=False)
        model.fc = nn.Linear(1024, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Linear(2048, num_classes)
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(1280, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model