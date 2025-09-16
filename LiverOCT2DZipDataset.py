from torch.utils.data import Dataset
import os
from PIL import Image
import torchvision.transforms as trf
import torch
import CONFIG
import csv 
import numpy as np
import cv2
import matplotlib.pyplot as plt
import zipfile
import io
import random
from tqdm import tqdm

FIVE_FOLD_SPLIT_FILE = "five_fold.csv"
BASE_PATH_TAG = "[BASE_PATH]"

def extractZip(input_zip,attempts=5):
    
    for i in range(attempts):
        try:
            print("reading zip file...",end="")
            input_zip=zipfile.ZipFile(input_zip)
            zipDict = {name.split("/",1)[-1]: input_zip.read(name) for name in tqdm(input_zip.namelist(),desc='read zip file')}
            input_zip.close()
            return zipDict
        except:
            print("ERROR IN READING ZIP "+ "Try Again" if i + 1 < attempts else "STOP")
    input_zip.close()
    raise zipfile.BadZipFile("ERROR IN ZIP FILE")

def listTopNFolder(zipDict,n):
    fileList = zipDict.keys()
    topFolder = ["/".join(x.split("/")[:n]) for x in fileList]
    topFolder = list(set(topFolder))
    return topFolder

def listWithPrefix(zipDict,prefix,maxDepth):
    fileList = zipDict.keys()
    fileList = [x for x in fileList if x.startswith(prefix)]
    fileList = ["/".join(x.split("/")[:maxDepth]) for x in fileList]
    fileList = list(set(fileList))
    return fileList

class LiverOCT2DZipDataset(Dataset):
    def __init__(self,zipDict,split,fiveFold,applyClassBalance):
        super().__init__()
        self.zipDict = zipDict
        topFolderList = listTopNFolder(self.zipDict,1)
        labelFolderList = sorted(topFolderList)
        labelFolderList = [x for x in labelFolderList if not x.endswith(".csv")]
        labelFolderList.remove("")
        self.dataList = list()
        self.split = split
        self.fiveFold = fiveFold
        self.volToIdDict = getVolToIdDict(None,self.zipDict) # if zipDict is not used, zipDict is None

        if len(CONFIG.ARG_USED_LABEL) == 2:
            idToVec = {
                0: torch.tensor([0],dtype=torch.float),
                1: torch.tensor([1],dtype=torch.float),
            }
            self.labelVecLen = 1
        elif CONFIG.ARG_COMBINE_CANCER:
            idToVec = {
                0: torch.tensor([0],dtype=torch.float),
                1: torch.tensor([1],dtype=torch.float),
                2: torch.tensor([1],dtype=torch.float),
                3: torch.tensor([1],dtype=torch.float),
            }
            self.labelVecLen = 1
        else:
            idToVec = torch.eye(len(CONFIG.ARG_USED_LABEL))
            self.labelVecLen = len(CONFIG.ARG_USED_LABEL)
        
        if CONFIG.ARG_COMBINE_CANCER:
            idToVec = {
                0: torch.tensor([0],dtype=torch.float),
                1: torch.tensor([1],dtype=torch.float),
                2: torch.tensor([1],dtype=torch.float),
                3: torch.tensor([1],dtype=torch.float),
            }
            self.labelVecLen = 1
        
        self.labelToVec = {lab:idToVec[id] for id,lab in enumerate(CONFIG.ARG_USED_LABEL)}

        f = io.StringIO(self.zipDict[FIVE_FOLD_SPLIT_FILE].decode("utf-8"))
        reader = csv.reader(f)
        self.splitList = [list(row) for row in reader]
        f.close()
        
        self.splitList = [(x[0].replace(BASE_PATH_TAG,""),x[1]) for x in self.splitList]

        assert split == "train" or split == "test", str(split) + " is not possible"

        if split == "train":
            self.splitList = [x[0] for x in self.splitList if int(x[1]) != self.fiveFold]
            self.augment = True
        elif split == "test":
            self.splitList = [x[0] for x in self.splitList if int(x[1]) == self.fiveFold]
            self.augment = False
        
        totalSliceDict = dict()
        for labelFolder in labelFolderList:
            if labelFolder not in CONFIG.ARG_USED_LABEL:
                continue
            totalSliceDict[labelFolder] = 0
            imgFolderList = listWithPrefix(self.zipDict,labelFolder,2)
            imgFolderList.sort()
            imgFolderList = [x for x in imgFolderList if x in self.splitList]
            
            for imgFolder in imgFolderList:
                imgList = sorted([(imgFolder,labelFolder, x) for x in listWithPrefix(self.zipDict,imgFolder,3) if x[-1] != "/"])
                totalSliceDict[labelFolder] += len(imgList)
                self.dataList.extend(imgList)
            
        
        ###apply class balancing
        if applyClassBalance:
            minClassNum = min([x[1] for x in totalSliceDict.items()])
            print("REDUCTION TO",minClassNum,"SLICES")
            random.Random(0).shuffle(self.dataList)
            newDataList = list()
            sliceCountDict = {x:0 for x in totalSliceDict.keys()}

            for el in self.dataList:
                label = el[1]
                if sliceCountDict[label] < minClassNum:
                    newDataList.append(el)
                    sliceCountDict[label] += 1
            self.dataList = newDataList

        print("using",len(self.dataList),"slices for",split,"split")
               
        self.imgToTensor = trf.ToTensor()
        self.augmentTransform = torch.nn.Sequential(
            trf.RandomHorizontalFlip(p=0.5),
            trf.RandomResizedCrop(size=(CONFIG.IMG_SIZE,CONFIG.IMG_SIZE),scale=(0.7,1),antialias=True,interpolation=trf.InterpolationMode.BILINEAR),
        )

        self.resizeTransform = trf.Resize(size=(CONFIG.IMG_SIZE,CONFIG.IMG_SIZE),antialias=True,interpolation=trf.InterpolationMode.BILINEAR)
        self.toGrayscale = trf.Grayscale()
        self.normalizeImg = trf.Normalize(mean=CONFIG.IMG_NORM_MEAN,std=CONFIG.IMG_NORM_STD,inplace=True)

        self.numFromPath = lambda x: int(x.split("_")[-1].split(".")[0])
    
    def getLabelVecLen(self):
        return self.labelVecLen
    
    def __len__(self):
        return len(self.dataList)
    
    def __getitem__(self,idx):
        imgFolder, diseaseLabel, imgPath = self.dataList[idx]
        f = io.BytesIO(self.zipDict[imgPath])
        img = Image.open(f)
        if CONFIG.ARG_MEDIAN_CROP:
            img = np.array(img)
            img = self.preprocessImg(img)
        img = self.prepareImg(img)
    
        localSliceId = self.numFromPath(imgPath)
        volumeId = self.volToIdDict[imgFolder.split("/")[-1]]
        sliceId = volumeId * CONFIG.SLICES_PER_VOLUME + localSliceId

        labelVec = self.labelToVec[diseaseLabel]

        f.close()

        return img, labelVec, sliceId

    def prepareImg(self,img):
        img = self.toGrayscale(img) #to get only one channel
        img = self.imgToTensor(img)
        if self.augment:
            img = self.augmentTransform(img)
            img = img + torch.normal(mean=0,std=(0.1/255),size=img.size()) # (0.1/255) because our image is scaled from 0 to 1, in the paper its from 0 to 255
        else:
            minDim = min(img.size()[1],img.size()[2])
            img = trf.CenterCrop(minDim)(img)
            img = self.resizeTransform(img)
        img = self.normalizeImg(img)
        return img

    def preprocessImg(self,img):
        blurImg = cv2.medianBlur(img,61,0)
        medianOfImg = np.median(img)
        img[blurImg<medianOfImg] = 0

        retImg = Image.fromarray(img)
        return retImg

def getVolToIdDict(datasetPath,zipDict = None):

    if zipDict is not None:
        csvStr = zipDict[FIVE_FOLD_SPLIT_FILE]
        f = io.StringIO(csvStr.decode("utf-8"))
    else:
        f = open(datasetPath + FIVE_FOLD_SPLIT_FILE,newline="")

    reader = csv.reader(f)
    dataList = [list(row) for row in reader]
    f.close()
    dataList = [x[0].split("/")[-1] for x in dataList]
    volToIdDict = {name:id for id,name in enumerate(dataList)}
    return volToIdDict