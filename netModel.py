import torch
import torchvision
import torch.nn as nn
import timm

def createResNet50Model(numOutFeatures,addActivation,numInChannel=1): 

    #create pretrained model
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)

    #change input other channel num, keep weights
    avgWeight = torch.mean(model.conv1.weight,1,True)
    newWeights = torch.cat((avgWeight,)*numInChannel,1)
    newConv1 = nn.Conv2d(numInChannel,64,kernel_size=(7,7),stride=(2,2),padding=(3,3),bias=False)
    newConv1.weight = nn.Parameter(newWeights)
    model.conv1 = newConv1

    #create new output layer
    newOutLayer = nn.Linear(in_features=2048,out_features=numOutFeatures)
    nn.init.xavier_uniform_(newOutLayer.weight)
    model.fc = newOutLayer

    if addActivation:
        if numOutFeatures == 1:
            model = nn.Sequential(model,nn.Sigmoid())
        else:
            model = nn.Sequential(model,nn.Softmax(dim=1))

    return model

def createXception(numOutFeatures,addActivation,numInChannel=1):
    model = timm.create_model('xception', pretrained=True)

    #change input other channel num, keep weights
    avgWeight = torch.mean(model.conv1.weight,1,True)
    newWeights = torch.cat((avgWeight,)*numInChannel,1)
    newConv1 = nn.Conv2d(numInChannel,32,kernel_size=(3,3),stride=(2,2),bias=False)
    newConv1.weight = nn.Parameter(newWeights)
    model.conv1 = newConv1

    #create new output layer
    newOutLayer = nn.Linear(in_features=2048,out_features=numOutFeatures)
    nn.init.xavier_uniform_(newOutLayer.weight)
    model.fc = newOutLayer



    print(model)

    if addActivation:
        if numOutFeatures == 1:
            model = nn.Sequential(model,nn.Sigmoid())
        else:
            model = nn.Sequential(model,nn.Softmax(dim=1))

    return model