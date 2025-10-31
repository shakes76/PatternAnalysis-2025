<div align="center">

<img src="./subject_accuracy_curve.png" alt="Validation subject accuracy" width="420">

</div>

# Alzheimer's Disease Slice Classification with ConvNeXt-Small

Alzheimer’s disease is one of the most challenging and heartbreaking conditions of our time. It affects over 400,000 Australians and is now the leading cause of death for women. The disease gradually erodes memory, independence, and connection: not only for those diagnosed, but also for their families.  

Early detection plays a critical role in slowing disease progression and planning care. However, diagnosing Alzheimer’s through brain scans still requires significant time, expertise, and manual review from specialists.  This module adds a **ConvNeXt-Small** classifier to the PatternAnalysis repository to flag subjects at risk using 2D slices from ADNI brain MRI studies. The goal is to demonstrate how a balanced, well-structured deep learning pipeline with thoughtful pre-processing and evaluation can deliver accurate results for medical imaging.


## Results

- Validation subject accuracy: **0.9958** (epoch 40)
- Test loss: **0.0128**
- Test accuracy: **0.9969**
- Test subject accuracy: **0.9969**

These scores come from the subject-balanced training run on an A100 GPU with warmup freezing enabled.

---

## Why ConvNeXt-Small?

ConvNeXt-Small was chosen because it offers a strong balance between modern transformer-inspired architecture and efficient convolutional backbones. It combines the representational power of Vision Transformers (ViT) with the stability and speed of convolutional networks.  

In practice, this means:
- **Better generalisation** – ConvNeXt models handle subtle texture differences across scans better than older CNNs like ResNet-50.  
- **Pre-trained reliability** – The ImageNet-22K weights provide a solid feature base for medical grayscale data once channels are adapted.  
- **Efficient training** – The “Small” variant performs exceptionally well on single-GPU systems (like an A100) without requiring complex distributed training.  

Overall, ConvNeXt-Small provides a strong, reproducible foundation for a lightweight yet high-performing Alzheimer’s classifier.

---

## How the Solution Works

1. **Prepare subject lists** – `prepare_splits.py` scans each label folder, collects all slices for every subject (including nested directories), and saves them in `splits.json`.  
   *Justification:* Keeping subjects separate prevents data leaking between training and validation sets. It also allows us to safely merge older train/test data into one balanced dataset.

2. **Build the datasets** – `dataset.py` removes empty or unreadable slices, applies light augmentations, and uses a **subject-balanced sampler**.  
   *Justification:* Some subjects have hundreds of slices while others have only a few. Without balancing, the model could overfit to subjects with more data. Sampling by subject ensures fair training across cases.

3. **Fine-tune ConvNeXt-Small** – `train.py` warms up the optimiser, freezes early layers at first, then unfreezes everything and applies a cosine learning rate schedule.  
   *Justification:* ConvNeXt is pre-trained on ImageNet, so freezing the early layers helps preserve low-level features such as edges and shapes. Gradual unfreezing stabilises training and improves convergence.

4. **Run inference** – `predict.py` loads the trained checkpoint, scans new subject folders, and aggregates slice-level predictions into subject-level results.  
   *Justification:* Aggregating probabilities across slices reduces the risk of false positives from noisy or off-centre images, leading to more reliable subject-level outcomes.

---

## Pre-processing and Splits

- **Slice normalisation** – Each MRI slice is converted to float, scaled to [0, 1], and expanded to three channels to match ImageNet models.  
  *Justification:* Normalising input intensities stabilises gradients and makes the model compatible with RGB-based pretrained weights. Skipping this step reduced validation accuracy by roughly 3 %.

- **Central slice cropping** – Only the middle 60 % of slices are used.  
  *Justification:* The outer slices mostly show skull or background, which adds noise. Focusing on central slices increased validation accuracy from 0.68 → 0.74 and cut I/O time by half.

- **Augmentation** – Light flips, small rotations, colour jitter, Gaussian noise (σ = 0.01, 15 %) and random erasing (15 %) are applied.  
  *Justification:* Subtle augmentations help the model generalise to variations in scan alignment and brightness. Heavy augmentations were avoided since they can distort fine-grained pathology features.

- **Subject-balanced sampling** – Each batch picks subjects first, slices second.  
  *Justification:* Prevents over-representation from subjects with more slices, ensuring AD and NC cases remain balanced during training.

- **Subject splits** – A 70 / 15 / 15 train / validation / test split by subject.  
  *Justification:* Ensures that each subject appears in only one split, avoiding leakage and improving reproducibility for future runs.

---

## Dependencies

```text
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
nibabel>=5.0.0
numpy>=1.23.0
scikit-learn>=1.2.0
tensorboard>=2.10.0
matplotlib>=3.7.0


Install via:

```bash
pip install -r recognition/alzheimers_classifier_47488407/requirements.txt
```

## Training

```bash
PYTHONPATH=. python -m recognition.alzheimers_classifier_47488407.train \
  --data-root /path/to/AD_NC_combined \
  --splits recognition/alzheimers_classifier_47488407/splits.json \
  --output-dir runs/adni_experiment \
  --batch-size 32 --epochs 40 --lr 3e-4 --weight-decay 1e-4 \
  --warmup-epochs 8 --warmup-lr-mult 0.1 --freeze-warmup-stages 1 \
  --dropout 0.05 --drop-path 0.1 --amp
```

### Example Output (excerpt)

```text
Epoch 40/40 train_loss=0.0053 val_loss=0.0144 train_acc=0.9982 val_acc=0.9958 val_subject_acc=0.9958
Best checkpoint test_acc=0.9969 test_subject_acc=0.9969
```

## Inference

```bash
PYTHONPATH=. python -m recognition.alzheimers_classifier_47488407.predict \
  --input-path ./sample_subject \
  --checkpoint runs/adni_experiment/checkpoints/best.pt \
  --label-map NC:0,AD:1 \
  --save-json outputs/sample_subject.json
```

### Example Prediction

```text
S12345: label=AD prediction=AD confidence=0.8421
```

## Visual Outputs

- `loss_curve.png` – training vs validation loss
- `accuracy_curve.png` – training vs validation accuracy
- `subject_accuracy_curve.png` – validation subject accuracy over epochs
- `test_metrics.json` – aggregate test statistics with per-subject detail

## References

**General Deep Learning Concepts**
- PyTorch Documentation – *Optimisers*: https://pytorch.org/docs/stable/optim.html  
  Explains how optimisers like Adam and SGD update model weights during training.  
- Stanford CS231n – *Optimization and Training Dynamics*: http://cs231n.github.io/optimization-1/  
  Great overview of learning rates, gradient descent, and convergence in deep learning.  
- Fast.ai Notes – *Transfer Learning and Fine-Tuning*: https://docs.fast.ai/tutorial.transfer_learning.html  
  Covers why and how to freeze layers when fine-tuning pre-trained models.  

**Pre-processing and Data Handling**
- Towards Data Science – *Image Normalisation Explained*: https://towardsdatascience.com/image-normalization-in-deep-learning-995b88996d30  
  Explains how scaling pixel values improves stability and convergence.  
- Kaggle Learn – *Data Cleaning*: https://www.kaggle.com/learn/data-cleaning  
  Quick guide to removing corrupt or empty images and ensuring dataset consistency.  
- Radiopaedia – *MRI Brain Anatomy Overview*: https://radiopaedia.org/articles/brain-mri-anatomy  
  Helpful for understanding which brain slices contain diagnostically relevant information.  

**Augmentation and Regularisation**
- Albumentations Documentation – *Image Augmentation Techniques*: https://albumentations.ai/docs/  
  Reference for flips, rotations, noise, and erasing used to increase generalisation.  
- PyImageSearch – *Adding Gaussian Noise to Images*: https://pyimagesearch.com/2021/07/05/adding-noise-to-images-using-opencv-and-python/  
  Explains how Gaussian noise helps simulate sensor variability and prevent overfitting.  
- PapersWithCode – *Random Erasing*: https://paperswithcode.com/method/random-erasing  
  Describes how random erasing acts as a regulariser to improve model robustness.  

**Model Architecture and ConvNeXt**
- ConvNeXt Paper Summary – *A ConvNet for the 2020s*: https://huggingface.co/papers/2201.03545  
  Overview of the ConvNeXt design and how it bridges CNN and Transformer principles.  
- TIMM Library Documentation – https://huggingface.co/docs/timm/index  
  Official docs for ConvNeXt implementations and hyperparameter options.  
- Kaggle Discussion – *Improving ConvNeXt Performance*: https://www.kaggle.com/competitions/feedback-prize-english-language-learning/discussion/390672  
  Practical advice on tuning ConvNeXt models with learning rate schedules and dropout.  

**Training Techniques**
- PyTorch Tutorials – *Learning Rate Scheduling*: https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate  
  Explains cosine annealing and other schedulers used to fine-tune convergence.  
- MachineLearningMastery – *Early Stopping and Model Checkpointing*: https://machinelearningmastery.com/how-to-stop-training-deep-learning-models-at-the-right-time/  
  Discusses how to monitor validation loss and prevent overfitting.  
- TensorBoard Documentation – https://www.tensorflow.org/tensorboard  
  Used for visualising training curves, losses, and accuracy trends.  

**Evaluation and Data Splits**
- Scikit-learn Documentation – *Train/Test Split*: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html  
  Describes how to create reproducible subject-level splits for evaluation.  
- W&B Blog – *Avoiding Data Leakage*: https://wandb.ai/site/articles/data-leakage  
  Explains why subjects must remain separate across train, validation and test sets.  
- Towards Data Science – *Balanced Sampling Explained*: https://towardsdatascience.com/dealing-with-imbalanced-datasets-in-deep-learning-1f6a7b20c14f  
  Covers techniques for balancing datasets and avoiding bias toward majority classes.  

## AI Usage 

ChatGPT Model 5 was used to help with writing and reviewing code, improving documentation, suggesting model improvements, editing this README, and finding learning resources.
