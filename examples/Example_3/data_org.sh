#!/bin/bash

cd feature_store

# organizing train
mv ./valset/event000021* ./trainset/
mv ./testset/event000021* ./trainset/

# organizing valid
mv ./trainset/event0000290* ./valset/
mv ./trainset/event0000291* ./valset/
mv ./trainset/event0000292* ./valset/
mv ./trainset/event0000293* ./valset/
mv ./trainset/event0000294* ./valset/
mv ./testset/event0000290* ./valset/
mv ./testset/event0000291* ./valset/
mv ./testset/event0000292* ./valset/
mv ./testset/event0000293* ./valset/
mv ./testset/event0000294* ./valset/

# organizing test
mv ./trainset/event0000295* ./testset/
mv ./trainset/event0000296* ./testset/
mv ./trainset/event0000297* ./testset/
mv ./trainset/event0000298* ./testset/
mv ./trainset/event0000299* ./testset/
mv ./valset/event0000295* ./testset/
mv ./valset/event0000296* ./testset/
mv ./valset/event0000297* ./testset/
mv ./valset/event0000298* ./testset/
mv ./valset/event0000299* ./testset/