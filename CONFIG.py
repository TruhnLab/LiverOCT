IMG_NORM_MEAN = (0.449,) #mean of [0.485, 0.456, 0.406]
IMG_NORM_STD = (0.226,) ##mean of [0.229, 0.224, 0.225]

IMG_SIZE = 256

SLICES_PER_VOLUME = 2048

DATASET_PATH_LOCAL = "/home/patrick/datasets/Leber_OCT_Slice/"

ZIP_DATASET_LOCAL = "/home/patrick/datasets/Leber_OCT_Slice.zip"
ZIP_DATASET_HPC = "[You can add a path to a computing cluster here]"

SAVE_MODEL_PATH = "[You can add a path to a computing cluster here]"


LABEL_CCC = "CCC"
LABEL_CRLM = "CRLM"
LABEL_HCC = "HCC"
LABEL_LIVER_PARENCHYMA = "Leber_Parenchym"

POSSIBLE_LABEL = [
    LABEL_LIVER_PARENCHYMA,
    LABEL_CCC,
    LABEL_CRLM,
    LABEL_HCC,
]

ARG_USED_LABEL = POSSIBLE_LABEL
ARG_FIVE_FOLD = None
ARG_LEARNING_RATE = None
ARG_EPOCH_NUM = None
ARG_BATCH_SIZE = None
ARG_USE_WANDB = None
ARG_WANDB_STRING = None
ARG_ON_HPC = None
ARG_MEDIAN_CROP = None
ARG_CLASS_BALANCE = None
ARG_USED_NET_MODEL = None
ARG_COMBINE_CANCER = None

MODEL_RESNET50 = "resnet50"
MODEL_XCEPTION = "xception"

POSSIBLE_MODEL = [
    MODEL_RESNET50,
    MODEL_XCEPTION,
]