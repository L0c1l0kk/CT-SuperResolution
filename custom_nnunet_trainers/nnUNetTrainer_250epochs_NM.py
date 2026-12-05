from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import (
    nnUNetTrainer_250epochs
)


class nnUNetTrainer_250epochs_NM(nnUNetTrainer_250epochs): #no mirroring

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation, dummy_2d, patch_size, mirror_axes = (
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        )

        self.inference_allowed_mirroring_axes = None

        return rotation, dummy_2d, patch_size, None