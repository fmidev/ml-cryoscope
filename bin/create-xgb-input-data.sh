#!/usr/bin/env bash
# Snow Water Equivalent (SWE) and Snow Depth (SD)
# training / validation dataset preparation script
# script assumes you have selected training/validation locations and have already fetched the SNOWCAP SWE and SD data

cd /home/ubuntu/data/cryoscope/snowmodel/

#training_lonlats_file='snowcap_scandi_alps_training_lonlats.txt'
#validation_lonlats_file='snowcap_scandi_alps_validation_lonlats.txt'

snowcap_input_training='training_inputs/SNOWCAP_swe_sde_scandi_alps_training.csv'
snowcap_input_validation='validation_inputs/SNOWCAP_swe_sde_scandi_alps_validation.csv'

# fetch snowcap and clms data
python ts-snowcap.py # training/valid
python ts-clms.py # training because locations are ECAD&EOBS stations only 

# fetch static data 
./fetch-static-snowcap.sh
#./fetch-static-clms.sh 

# fetch reanalysis data (era5l_features.yml)
python ts-reanalysis-snowcap.py # training/valid  
python ts-reanalysis-clms.py # training because locations are ECAD&EOBS stations only 

# merge datasets
python merge-snowcap-inputs.py # training/valid
#python merge-clms-inputs.py # training only




