# 2D OASIS Brain Dataset with UNet
The first stage I am aiming to solve the 2D OASIS brain data set with **improved UNet**.

If possbile I will then try to solve the 3D dataset with the 3D improved UNet.

Aims: The goal for 2D OASIS problem should have all labels with a minimum Dice similarity coefficient of 0.9 on the test set.

The src fold has been created with required files:
- modules.py
- dataset.py
- train.py
- predict.py
- README.MD

The configs fold has been created with basic configs in `default.yaml`.