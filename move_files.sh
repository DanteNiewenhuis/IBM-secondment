#!/bin/bash

for filename in /scratch-shared/dniewenhuis/IBM/experiments/*; do 

    echo $filename

    EXPERIMENT_NAME="${filename##*/}"

    echo $EXPERIMENT_NAME

    cp -r $filename /home/dniewenhuis/IBM/experiments/$EXPERIMENT_NAME

done