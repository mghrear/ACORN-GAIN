#!/bin/bash

mkdir trackml_detector_csv
mkdir trackml_data

wget -P ./trackml_detector_csv/ https://cernbox.cern.ch/remote.php/dav/public-files/Nf0zSvfJcshdhIP/detector.csv

wget -P ./trackml_data/ https://cernbox.cern.ch/remote.php/dav/public-files/Nf0zSvfJcshdhIP/training_part01.tar
wget -P ./trackml_data/ https://cernbox.cern.ch/remote.php/dav/public-files/Nf0zSvfJcshdhIP/training_part09.tar
cd trackml_data
tar -xvf training_part01.tar
tar -xvf training_part09.tar
rm training_part01.tar
rm training_part09.tar
gunzip *.gz