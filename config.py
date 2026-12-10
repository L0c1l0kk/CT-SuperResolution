HFValid="/home/loci/data/HFValid_Collection_v3"
Fischer="/home/loci/data/Fischer"
metadata=HFValid+"/HFValid_Metadata.csv"
HFValid_pred_path="/home/loci/data/HFValid/predictions"
Fischer_pred_path="/home/loci/data/Fischer/predictions"
nnunet_path="/home/loci/data/nnUNet"

TARGETS = ["femur_left", "femur_right"]
FISCHER_TARGETS = [
    "sacrum",
    "femur_left",
    "femur_right",
    "hip_left",
    "hip_right",
]

TS_FISCHER_MAP = {
    "sacrum": "Sacrum",
    "femur_left": "Femur_L",
    "femur_right": "Femur_R",
    "hip_left": "Hip_L",
    "hip_right": "Hip_R",
}