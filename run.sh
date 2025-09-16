# command to train and evaluate the model using different parameter
#
# -fold [a]
# [a]: fold that is used for testing and not for training. possible values: 0, 1, 2, 3, 4
#
# -bs [b]
# [b] batch size
# 
# -lr [c]
# [c] learning rate
#
# -ep [d]
# [d] number of epochs
# 
# -wb
# if present: log in weights and biases
# 
# -wbStr [e]
# [e] string naming the run when weighs and biases is used
#
# -net [f]
# [f] used network architecture possible values: resnet50 xception
# 
# -label [g]
# [g] a string defining the used classes for training and evaluation. Consists of the different classes separated by comma. Possible values Leber_Parenchym,CCC,CRLM,HCC (this is also a valid value for -label) 
# CCC,CRLM would be 


# possible command
python3 trainLoop.py \
    -fold 0 \
    -bs 8 \
    -lr 5e-5 \
    -ep 1 \
    -wb \
    -wbStr "evaluation run" \
    -net xception \
    -label Leber_Parenchym,CCC,CRLM,HCC \
    /