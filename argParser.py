import sys
import CONFIG

def getValOfArg(arg,printArg=True):
    if arg in sys.argv:
        val = sys.argv[sys.argv.index(arg)+1]
        print(arg,"\t",val) if printArg else None
        return val
    else:
        print(arg,"\t","not given") if printArg else None
        return None


def inArg(arg,printArg=True):
    print(arg,"\t","given" if (arg in sys.argv) else "not given") if printArg else None
    return (arg in sys.argv)

def initArgs(): #writes the given arguments to the global variables
    
    CONFIG.ARG_FIVE_FOLD = int(getValOfArg("-fold"))

    CONFIG.ARG_LEARNING_RATE = float(getValOfArg("-lr"))

    CONFIG.ARG_EPOCH_NUM = int(getValOfArg("-ep"))

    CONFIG.ARG_BATCH_SIZE = int(getValOfArg("-bs"))

    CONFIG.ARG_USE_WANDB = inArg("-wb")

    CONFIG.ARG_COMBINE_CANCER = inArg("-cc")

    CONFIG.ARG_WANDB_STRING = str(getValOfArg("-wbStr"))

    CONFIG.ARG_ON_HPC = inArg("-hpc")

    CONFIG.ARG_MEDIAN_CROP = inArg("-mCrop")

    CONFIG.ARG_CLASS_BALANCE = inArg("-cb")
    if inArg("-net"):
        CONFIG.ARG_USED_NET_MODEL = str(getValOfArg("-net"))
    else: 
        CONFIG.ARG_USED_NET_MODEL = CONFIG.MODEL_RESNET50



    LABEL_ARG = "-label"
    if inArg(LABEL_ARG):
        CONFIG.ARG_USED_LABEL = getValOfArg(LABEL_ARG).split(",")
        assert len(CONFIG.ARG_USED_LABEL) >= 2
        for el in CONFIG.ARG_USED_LABEL:
            assert el in CONFIG.POSSIBLE_LABEL, "LABEL "+str(el)+" NOT ALLOWED"
    print("USED LABEL:",CONFIG.ARG_USED_LABEL)
