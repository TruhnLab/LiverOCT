#based on Matlab code from https://github.com/ubcbraincircuits/ninc-thorlab-telesto-example/blob/main/proc_oct_stacks.m
if __name__ == "__main__":
    from zipfile import ZipFile
    import xml.etree.ElementTree as ET
    import struct
    import numpy as np
    from PIL import Image
    import glob
    import os
    import multiprocessing
    import time
    import matplotlib.pyplot as plt

    FOLDER_TO_SLICE_LIST = ["CCC","CRLM","HCC","Leber_Parenchym"]

    HEADER_FILE = "Header.xml"
    DATA_FILE = "data\\Intensity.data"

    CONST_DIM = (2048,512,512)

    def extract_zip(inputFile):
        print("read .oct File",inputFile)
        inputZip=ZipFile(inputFile)
        return {name: inputZip.read(name) for name in inputZip.namelist()} #zipDictionary

    def extractDimensions(zipDict):
        xmlString = zipDict[HEADER_FILE]
        root = ET.fromstring(xmlString)
        nX = int(root.find('.//SizeX').text)
        nY = int(root.find('.//SizeY').text)
        nZ = int(root.find('.//SizeZ').text)
        return (nX,nY,nZ)

    def extractDataAsArray(zipDict,dimTup):
        nX,nY,nZ = dimTup
        tmp = struct.unpack(f'{nX*nY*nZ}f', zipDict[DATA_FILE])
        arr = np.array(tmp).reshape(nZ, nX, nY)
        arr = np.transpose(arr,(1,2,0))
        return arr

    def octFileToArr(pathToOCTFile):
        zipDict = extract_zip(pathToOCTFile)
        dim = extractDimensions(zipDict)
        outArr = extractDataAsArray(zipDict,dim)
        return outArr
    
    def saveSlice(argTup):
        arr,idx,splitSlice,folder,fileBaseName = argTup
        if splitSlice:
            imgFileNameA = folder + "/" + fileBaseName + str(idx) + ".png"
            
            imgA = Image.fromarray(arr[idx,:512,:])
            imgA = imgA.convert("L")
            imgA.save(imgFileNameA)

            imgFileNameB = folder + "/" + fileBaseName + str(idx+1024) + ".png"
            imgB = Image.fromarray(arr[idx,512:,:])
            imgB = imgB.convert("L")
            imgB.save(imgFileNameB)
        else:
            imgFileName = folder + "/" + fileBaseName + str(idx) + ".png"
            img = Image.fromarray(arr[idx,:,:])
            img = img.convert("L")
            img.save(imgFileName)

    def sliceCropAndSave(arr,folder):
        if arr.shape[1] != 1024 and arr.shape[1] != 512:
            print("ERROR ARRAY FOR",folder,"HAS SHAPE",arr.shape)
            return
        splitSlice = (arr.shape[1] == 1024)
        
        folder = folder[:-1] if folder[-1] == "/" else folder
        fileBaseName = folder.split("/")[-1] + "_x_"
        argList = [(arr,idx,splitSlice,folder,fileBaseName) for idx in range(arr.shape[0])]
        [saveSlice(x) for x in argList]

    def getOCDFiles(folder,searchDepth=3):
        fileList = list()
        for i in range(searchDepth):
            folder = folder + "/*"
            fileList.extend(glob.glob(folder))
        fileList = [x for x in fileList if x.endswith(".oct")]
        filteredFileList = list()
        for folderToSlice in FOLDER_TO_SLICE_LIST:
            filteredFileList.extend( [x for x in fileList if folderToSlice in x])
        return filteredFileList

    def createTargetFolderDict(rawFolder,targetFolder):
        rawFileList = getOCDFiles(rawFolder)
        targetFolderDict = dict()
        for rawFile in rawFileList:
            targetFolderDict[rawFile] = rawFile.replace(rawFolder,targetFolder)
            targetFolderDict[rawFile] = targetFolderDict[rawFile].replace(".oct","")
        return targetFolderDict

    def translateTuple(tup):
        octFile,outFolder = tup
        if os.path.isdir(outFolder):
            print("SKIP",outFolder)
            return
        else:
            arr = octFileToArr(octFile)
            os.mkdir(outFolder)
            sliceCropAndSave(arr,outFolder)

    rawFolder = "/home/patrick/datasets/rawOCT/Leber"
    targetFolder = "/home/patrick/datasets/Leber_OCT_Slice"

    tupList = list(createTargetFolderDict(rawFolder=rawFolder,targetFolder=targetFolder).items())
    print("generated Tuple List; len:",len(tupList))
    with multiprocessing.Pool(4) as pool:
        pool.map(translateTuple,tupList)




