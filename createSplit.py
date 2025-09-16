import os
import random
random.seed(0,version=2)
FOLD_NUM = 5

DATASET_PATH = "/home/patrick/datasets/Leber_OCT_Slice/"
FIVE_FOLD_FILE = DATASET_PATH + "five_fold.csv"


outFileList = list()

#create folds
dirList = os.listdir(DATASET_PATH)
dirList = [x for x in dirList if not x.endswith(".csv")]
for dir in dirList:
    labelFolder = DATASET_PATH + dir
    imgList = os.listdir(labelFolder)
    patientList = [''.join(c for c in x if c.isdigit()) for x in imgList] #filter for patients
    patientList.sort()
    patientList = list(dict.fromkeys(patientList))
    imgPathList = [labelFolder + "/" + x for x in imgList]
    random.shuffle(patientList)
    for i in range(FOLD_NUM):
        startIdx = int(len(patientList)*i/FOLD_NUM)
        endIdx = int(len(patientList)*(i+1)/FOLD_NUM)
        currFold = patientList[startIdx:endIdx]
        for patient in currFold:
            patientPathList = [x for x in imgPathList if patient in x]
            patientPathList = [(x,i) for x in patientPathList]
            outFileList.extend(patientPathList)

print(outFileList)

fileString = ""
for el in outFileList:
    folderName = el[0].replace(DATASET_PATH,"[BASE_PATH]")
    fileString += folderName + "," + str(el[1]) + "\n"

f = open(FIVE_FOLD_FILE,"w")
f.write(fileString)
f.close()