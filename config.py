HFValid="/home/loci/data/HFValid_Collection_v3"
Fischer="/home/loci/data/Fischer"
metadata=HFValid+"/HFValid_Metadata.csv"
HFValid_pred_path="/home/loci/data/HFValid/predictions"
Fischer_pred_path="/home/loci/data/Fischer/predictions"
nnunet_path="/home/loci/data/nnUNet"

TARGETS = ["femur_left", "femur_right"]
FISCHER_TARGETS_TOTAL = [
    "sacrum",
    "femur_left",
    "femur_right",
    "hip_left",
    "hip_right",
]