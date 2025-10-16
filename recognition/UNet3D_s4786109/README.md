# Title Holder

## Task Description
This repository provides a solution to segment the (downsampled) Prostate 3D data set implemented in Pytorch. The algorithm aim to pre-process dataset, train model, and predict/segment medical images with attempt to achieve a good dice similarity coefficient score. 

## Algorithm & Problem
(A paragraph)

## How it work
(A paragraph)

## Figure / Visualisation
Code usage:


## Dependencies
Data should be placed within data folder and named semantic_MRs / semantic_labels_only.
Trained model will be placed within model folder and named model.pth. The direct location will be sourced when prediction was performed.

Refers to requirements.txt for external libraries.

Reproduciblility of the results may not be guranteed due to randomness in training. However, data splitting involves the use of seed 42.

## Example input / Output / Plots

Training Results
The 3D improved U-Net model was trained for 16 epochs. 
Important information in summary was cliped as following:

Epoch 1/16: 100%|██████████| 84/84 [05:46<00:00,  4.13s/it, loss=0.4247]
Train loss: 0.4247 | Val loss: 0.2609 | Val Dice (mean,no-bg): 0.4525
Val Dice per class (no-bg): [9.501e-01 7.307e-01 5.816e-01 0.000e+00 3.000e-04]

Epoch 2/16: 100%|██████████| 84/84 [05:04<00:00,  3.62s/it, loss=0.2137]
Train loss: 0.2137 | Val loss: 0.1539 | Val Dice (mean,no-bg): 0.5254
Val Dice per class (no-bg): [0.9649 0.8245 0.8004 0.0361 0.0012]

Epoch 3/16: 100%|██████████| 84/84 [05:08<00:00,  3.67s/it, loss=0.1474]
Train loss: 0.1474 | Val loss: 0.1132 | Val Dice (mean,no-bg): 0.6523
Val Dice per class (no-bg): [0.9722 0.8709 0.8519 0.3075 0.2588]

Epoch 4/16: 100%|██████████| 84/84 [05:07<00:00,  3.66s/it, loss=0.1080]
Train loss: 0.1080 | Val loss: 0.0886 | Val Dice (mean,no-bg): 0.7988
Val Dice per class (no-bg): [0.9765 0.8803 0.8824 0.5827 0.6722]

Epoch 5/16: 100%|██████████| 84/84 [05:16<00:00,  3.77s/it, loss=0.0992]
Train loss: 0.0992 | Val loss: 0.0820 | Val Dice (mean,no-bg): 0.7454
Val Dice per class (no-bg): [0.9775 0.8917 0.9105 0.5679 0.3795]

Epoch 6/16: 100%|██████████| 84/84 [05:14<00:00,  3.75s/it, loss=0.0872]
Train loss: 0.0872 | Val loss: 0.0706 | Val Dice (mean,no-bg): 0.8611
Val Dice per class (no-bg): [0.9805 0.9019 0.9284 0.7108 0.784 ]

Epoch 7/16: 100%|██████████| 84/84 [05:06<00:00,  3.65s/it, loss=0.0765]
Train loss: 0.0765 | Val loss: 0.0656 | Val Dice (mean,no-bg): 0.8884
Val Dice per class (no-bg): [0.9819 0.9111 0.9322 0.7967 0.8199]

Epoch 8/16: 100%|██████████| 84/84 [05:08<00:00,  3.67s/it, loss=0.0696]
Train loss: 0.0696 | Val loss: 0.0623 | Val Dice (mean,no-bg): 0.8989
Val Dice per class (no-bg): [0.9825 0.9114 0.9437 0.8205 0.8365]

Epoch 9/16: 100%|██████████| 84/84 [05:14<00:00,  3.75s/it, loss=0.0689]
Train loss: 0.0689 | Val loss: 0.0604 | Val Dice (mean,no-bg): 0.9028
Val Dice per class (no-bg): [0.9827 0.9122 0.9408 0.8342 0.8439]

Epoch 10/16: 100%|██████████| 84/84 [05:11<00:00,  3.71s/it, loss=0.0627]
Train loss: 0.0627 | Val loss: 0.0591 | Val Dice (mean,no-bg): 0.8993
Val Dice per class (no-bg): [0.9833 0.9161 0.9362 0.8345 0.8266]

Epoch 11/16: 100%|██████████| 84/84 [05:07<00:00,  3.66s/it, loss=0.0623]
Train loss: 0.0623 | Val loss: 0.0579 | Val Dice (mean,no-bg): 0.9062
Val Dice per class (no-bg): [0.9835 0.9174 0.9471 0.8324 0.8508]

Epoch 12/16: 100%|██████████| 84/84 [05:00<00:00,  3.58s/it, loss=0.0586]
Train loss: 0.0586 | Val loss: 0.0551 | Val Dice (mean,no-bg): 0.9127
Val Dice per class (no-bg): [0.9843 0.919  0.9486 0.8541 0.8573]

Epoch 13/16: 100%|██████████| 84/84 [05:04<00:00,  3.63s/it, loss=0.0571]
Train loss: 0.0571 | Val loss: 0.0544 | Val Dice (mean,no-bg): 0.9129
Val Dice per class (no-bg): [0.9844 0.9209 0.9492 0.8494 0.8608]

Epoch 14/16: 100%|██████████| 84/84 [05:03<00:00,  3.61s/it, loss=0.0569]
Train loss: 0.0569 | Val loss: 0.0534 | Val Dice (mean,no-bg): 0.9127
Val Dice per class (no-bg): [0.9847 0.9214 0.9469 0.86   0.8507]

Epoch 15/16: 100%|██████████| 84/84 [05:11<00:00,  3.71s/it, loss=0.0552]
Train loss: 0.0552 | Val loss: 0.0531 | Val Dice (mean,no-bg): 0.9150
Val Dice per class (no-bg): [0.9848 0.9219 0.9491 0.8594 0.8596]

Epoch 16/16: 100%|██████████| 84/84 [05:27<00:00,  3.90s/it, loss=0.0559]
Train loss: 0.0559 | Val loss: 0.0529 | Val Dice (mean,no-bg): 0.9157
Val Dice per class (no-bg): [0.9848 0.9221 0.9493 0.8613 0.8612]

Test loss: 0.0511
Test Dice per class (no-bg): [0.985  0.9269 0.9588 0.8529 0.8661]
Test Dice (mean,no-bg): 0.9180

## Preprocessing
