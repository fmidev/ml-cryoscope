# ml-cryoscope

Machine learning tasks of work package 4 (WP4) in the [CryoSCOPE](https://cryoscope-project.eu/) project.

## SWE ML model

XGBoost model for daily snow water equivalent (SWE) predictions, trained on [SNOWCAP](https://snowcap.info/) SWE over Fenno-Scandinavia and the Alps. 

|output product|forecast|length|resolution|
|:-|:-|:-|:-|
|ECXENS|ECMWF ensemble, 50 members|15 days|500 m|
|ECXSF|ECMWF seasonal forecast, 51 members|215 days|2.8 km and 9 km|

Results and model iterations: [SnowLook](https://snowlook.cryo-scope.eu)

Details: [README-SWE.md](README-SWE.md)

## SD ML model

Snow depth model. In development.

## Streamflow ML model


##