import CONFIG
import wandb
import argParser
import multiprocessing as mp
import torch
from LiverOCT2DZipDataset import LiverOCT2DZipDataset,extractZip
from torch.utils.data import DataLoader
import torch.nn as nn
import torchmetrics.functional as tmf
from netModel import createResNet50Model, createXception
import random
import os
from PIL import Image
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

np.random.seed(0)
random.seed(0)
torch.manual_seed(0)
argParser.initArgs()

if CONFIG.ARG_USE_WANDB:
    wandb.login()
    wandbName = str(CONFIG.ARG_WANDB_STRING) + ";LR:"+ str(CONFIG.ARG_LEARNING_RATE) + ";BS:" + str(CONFIG.ARG_BATCH_SIZE) + ";EP:" + str(CONFIG.ARG_EPOCH_NUM) + ";DIS:" + ",".join(CONFIG.ARG_USED_LABEL)
    
    runVar = wandb.init(
        project="LiverOCT_SAVED_EVAL",
        config={
            "learning_rate": CONFIG.ARG_LEARNING_RATE,
            "epoch_num":CONFIG.ARG_EPOCH_NUM,
            "batch_size":CONFIG.ARG_BATCH_SIZE,
            "on_hpc":CONFIG.ARG_ON_HPC,
            "five_fold":str(CONFIG.ARG_FIVE_FOLD),
        },
        name=wandbName,
    )

NUM_WORKER = int(mp.cpu_count()/4)
DEVICE = "cuda"
LOG_INTERVAL = 125

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def logVal(name,val):
    val = val.item() if isinstance(val,torch.Tensor) else val
    print("LOG:",name,val)
    wandb.log({name:val},commit=False) if CONFIG.ARG_USE_WANDB else None


def getZipDataloader(split,fold,zipDict):
    g = torch.Generator()
    g.manual_seed(0)
    assert split == "train" or split == "test"
    isTrain = (split == "train")
    dataset = LiverOCT2DZipDataset(zipDict,split,fold,CONFIG.ARG_CLASS_BALANCE)
    loader = DataLoader(dataset,batch_size=CONFIG.ARG_BATCH_SIZE,shuffle=isTrain,num_workers=NUM_WORKER,generator=g,worker_init_fn=seed_worker)
    return loader

def getZipFoldSplitLoader(fold):
    zipPath = CONFIG.ZIP_DATASET_HPC if CONFIG.ARG_ON_HPC else CONFIG.ZIP_DATASET_LOCAL
    print("used dataset file:",zipPath)
    zipDict = extractZip(zipPath)
    trainLoader = getZipDataloader("train",fold,zipDict)
    testLoader = getZipDataloader("test",fold,zipDict)
    return trainLoader,testLoader


def trainOneEp(model,criterion,optimizer,trainLoader,thrshPart = None):
    model.train()
    runningLoss = 0
    epLoss = 0
    epLen = len(trainLoader)
    if thrshPart is not None:
        trainPredList = list()
        trainLabelList = list()

    for batch, (imgBatch, labelBatch,sliceIdBatch) in tqdm(enumerate(trainLoader),total=len(trainLoader)):
        imgBatch = imgBatch.to(DEVICE)
        labelBatch = labelBatch.to(DEVICE)
        sliceIdBatch = sliceIdBatch.to(DEVICE)
        imgBatch.size()
        pred = model(imgBatch)
        loss = criterion(pred,labelBatch)
        loss.backward()
        currLoss = loss.item()
        optimizer.step()
        optimizer.zero_grad()
        
        runningLoss += currLoss
        wandb.log({"train_loss":currLoss},commit=True) if CONFIG.ARG_USE_WANDB else None
        epLoss += currLoss
        if batch % LOG_INTERVAL == LOG_INTERVAL-1:
            print("loss:",runningLoss/LOG_INTERVAL,"batch",batch+1,"/",epLen)
            runningLoss = 0
        if thrshPart is not None:
            trainPredList.append(pred.to("cpu").detach())
            trainLabelList.append(labelBatch.to("cpu").detach())
    
    if thrshPart is not None:

        allPreds = torch.cat(trainPredList,dim=0).T
        print(allPreds)
        allLabel = torch.cat(trainLabelList,dim=0).T
        allLabel = allLabel.to(dtype=torch.int)
        isBinary = (len(CONFIG.ARG_USED_LABEL) == 2 or CONFIG.ARG_COMBINE_CANCER)
        threshDict = dict()
        for i,labelName in enumerate(CONFIG.ARG_USED_LABEL):
            if isBinary:
                if i == 1:
                    break
                labelName = "-".join(CONFIG.ARG_USED_LABEL)
            preds = allPreds[i]
            targets = allLabel[i]
            
            fpr,tpr,thresh = tmf.roc(preds,targets,task="binary")
            optIdx = torch.argmax(tpr - fpr)
            optThresh = thresh[optIdx].item()
            threshDict[labelName] = optThresh
        return threshDict


def plotConfMatr(confMatr):
    fig = plt.figure(figsize=(7,7))
    ax = sns.heatmap(confMatr,annot=True, annot_kws={"size": 16},cmap='Blues', fmt='g')
    ax.set(xlabel='True Class',ylabel='Predicted Class')
    usedLabel = ["Leber_Parenchym","Cancer"] if CONFIG.ARG_COMBINE_CANCER else CONFIG.ARG_USED_LABEL
    ax.set_xticklabels(usedLabel)
    ax.set_yticklabels(usedLabel)
    
    fig.canvas.draw()
    imgConfMatr = Image.frombytes('RGB',fig.canvas.get_width_height(),fig.canvas.tostring_rgb())
    return imgConfMatr

def logBinConfMatr(predClassList, targetClassList,optThreshold):
    confMatr_opt = tmf.confusion_matrix(predClassList,targetClassList,task="binary",threshold=optThreshold).T.cpu().detach().numpy()
    imgMatr_opt = plotConfMatr(confMatr_opt)
    print("opt confMatr:")
    print(confMatr_opt)
    print(confMatr_opt.tolist())

    confMatr_05 = tmf.confusion_matrix(predClassList,targetClassList,task="binary",threshold=0.5).T.cpu().detach().numpy()
    imgMatr_05 = plotConfMatr(confMatr_05)
    print("05 confMatr:")
    print(confMatr_05)
    print(confMatr_05.tolist())

    logConfMatr = lambda img, text:  wandb.log({text:wandb.Image(img,caption="Confusion Matrix")},commit=False)

    if CONFIG.ARG_USE_WANDB:
        logConfMatr(imgMatr_opt,"test" + "-".join(CONFIG.ARG_USED_LABEL)+"_opt")
        logConfMatr(imgMatr_05,"test" + "-".join(CONFIG.ARG_USED_LABEL)+"_05")

def logMultConfMatr(allPred,allTarget):
    predClassList = torch.argmax(allPred,dim=0)
    targetClassList = torch.argmax(allTarget,dim=0)
    confMatr = tmf.confusion_matrix(predClassList,targetClassList,task="multiclass",num_classes=len(CONFIG.ARG_USED_LABEL)).T
    print(confMatr)
    print(confMatr.tolist())
    imgConfMatr = plotConfMatr(confMatr)
    
    logConfMatr = lambda img, text:  wandb.log({text:wandb.Image(img,caption="Confusion Matrix")},commit=False)

    logConfMatr(imgConfMatr,"test" + "-".join(CONFIG.ARG_USED_LABEL)) if CONFIG.ARG_USE_WANDB else None



def evaluateModel(model,criterion,evalLoader,optDict,mode="test",applySigmoid=False):
    model.eval()
    predList = list()
    labelList = list()
    
    runningLoss = 0
    for batch, (imgBatch, labelBatch,sliceIdBatch) in enumerate(evalLoader):
        imgBatch = imgBatch.to(DEVICE)
        labelBatch = labelBatch.to(DEVICE)
        sliceIdBatch = sliceIdBatch.to(DEVICE)
        preds = model(imgBatch)
        runningLoss += criterion(preds,labelBatch).item()
        if applySigmoid:
            preds = nn.functional.sigmoid(preds)
        preds = preds.to("cpu").detach()
        labelBatch = labelBatch.to("cpu").detach()
        predList.append(preds)
        labelList.append(labelBatch)
    testLoss = runningLoss/len(evalLoader)
    logVal("test_loss",testLoss)
        
    allPreds = torch.cat(predList,dim=0).T
    allLabel = torch.cat(labelList,dim=0).T
    allLabel = allLabel.to(dtype=torch.int)

    results =list()
    wandbDict = dict()
    isBinary = (len(CONFIG.ARG_USED_LABEL) == 2 or CONFIG.ARG_COMBINE_CANCER)

    for i,labelName in enumerate(CONFIG.ARG_USED_LABEL):
        
        if isBinary:
            if i == 1:
                break
            labelName = "-".join(CONFIG.ARG_USED_LABEL)
        
        preds = allPreds[i]
        targets = allLabel[i]
        

        def pal(name,val):
            val = val.item() if isinstance(val,torch.Tensor) else val
            print(labelName,name,val)
            wandbDict.update({mode + "/" + labelName + "/" + name: val})
            results.append((name, val))

        auroc = tmf.auroc(preds,targets,task="binary")
        pal("auroc",auroc)

        acc_05 = tmf.accuracy(preds,targets,task="binary")
        pal("accuracy_05",acc_05)
        sens_recall_05 = tmf.recall(preds,targets,task="binary")
        pal("sensitivity_recall_05",sens_recall_05)
        spec_05 = tmf.specificity(preds,targets,task="binary")
        pal("specificity_05",spec_05)
        prec_05 = tmf.precision(preds,targets,task="binary")
        pal("precision_05",prec_05)
        pal("sens+spec_05",sens_recall_05+spec_05)
        f1_05 = tmf.f1_score(preds,targets,task="binary")
        pal("f1_05",f1_05)

        optThresh = optDict[labelName]
        pal("optThreshold",optThresh)

        acc_opt = tmf.accuracy(preds,targets,task="binary",threshold=optThresh)
        pal("accuracy_opt",acc_opt)
        sens_recall_opt = tmf.recall(preds,targets,task="binary",threshold=optThresh)
        pal("sensitivity_recall_opt",sens_recall_opt)
        spec_opt = tmf.specificity(preds,targets,task="binary",threshold=optThresh)
        pal("specificity_opt",spec_opt)
        prec_opt = tmf.precision(preds,targets,task="binary",threshold=optThresh)
        pal("precision_opt",prec_opt)
        pal("sens+spec_opt",sens_recall_opt+spec_opt)
        f1_opt = tmf.f1_score(preds,targets,task="binary",threshold=optThresh)
        pal("f1_opt",f1_opt)
    
        if isBinary:
            logBinConfMatr(preds, targets,optThresh)
    
    if not isBinary:
        logMultConfMatr(allPreds,allLabel)
        
    
    wandb.log(wandbDict,commit=False) if CONFIG.ARG_USE_WANDB else None
    return results

def calcAvgStats(resultsList,skipZero=False):
    valDict = dict()
    for el in resultsList:
        if el[1] == 0 and skipZero:
            continue
        if el[0] not in valDict:
            valDict[el[0]] = list()
        valDict[el[0]].append(el[1])
    retList = list()
    for key,val in valDict.items():
        avg = sum(val)/len(val)
        retList.append((key,avg))
    return retList

def logResults(logPrefix,resultList):
    logDict = {logPrefix + k:v for k,v in resultList}
    wandb.log(logDict,commit=False)


trainLoader, testLoader = getZipFoldSplitLoader(CONFIG.ARG_FIVE_FOLD)
if CONFIG.ARG_USED_NET_MODEL == CONFIG.MODEL_RESNET50:
    model = createResNet50Model(numOutFeatures=len(CONFIG.ARG_USED_LABEL) if len(CONFIG.ARG_USED_LABEL) != 2 and not CONFIG.ARG_COMBINE_CANCER else 1,addActivation=True).to(DEVICE)
if CONFIG.ARG_USED_NET_MODEL == CONFIG.MODEL_XCEPTION:
    model = createXception(numOutFeatures=len(CONFIG.ARG_USED_LABEL) if len(CONFIG.ARG_USED_LABEL) != 2 and not CONFIG.ARG_COMBINE_CANCER else 1,addActivation=True).to(DEVICE)
criterion = nn.BCELoss() if len(CONFIG.ARG_USED_LABEL) == 2 or CONFIG.ARG_COMBINE_CANCER else nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(),lr=CONFIG.ARG_LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG.ARG_EPOCH_NUM)

for ep in range(CONFIG.ARG_EPOCH_NUM):
    wandb.log({"epoch": ep},commit=False) if CONFIG.ARG_USE_WANDB else None
    optDict = trainOneEp(model,criterion,optimizer,trainLoader,thrshPart=1)
    print("optDict",optDict)
    scheduler.step()
    print("EPOCH DONE:",ep)
    results = evaluateModel(model,criterion,testLoader,optDict)
    avgResults = calcAvgStats(results)
    logResults("valid/avgAll/",avgResults) if CONFIG.ARG_USE_WANDB else None

    print(avgResults)

os.makedirs(CONFIG.SAVE_MODEL_PATH,exist_ok=True)
saveName = CONFIG.SAVE_MODEL_PATH+wandbName.replace(",","_").replace(";","_").replace(":","-")+".pt"
torch.save(model, saveName)
print("saved at",saveName)


wandb.log({},commit=True) if CONFIG.ARG_USE_WANDB else None # final commit




