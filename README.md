# 🧬 PepLLM
### peptide language model  

## 1. Model Introduction
PepLLM is a peptide-specific language model pre-trained on 13B-scale peptide sequence data. The model is built on a three-stream decoupled attention mechanism framework, which enables effective capture of peptide sequence features and structural patterns. Extensive validation on 16 diverse peptide-related downstream tasks demonstrates that PepLLM exhibits strong universal representation capabilities, outperforming traditional methods in peptide property prediction tasks.  

## 2. Dataset
### 2.1 Downstream Task Statistics
The training and independent test set sizes for 16 peptide downstream tasks are summarized in the table below:
| Task (Abbr.) | Task Name (Full) | Train Num | Test Num |
|--------------|------------------|-----------|----------|
| AMP          | Antimicrobial peptides | 45731 | 5082 |
| APP          | Antiparasitic Peptides | 510 | 92 |
| AVP          | Antiviral peptides | 951 | 105 |
| AAP          | Anti-angiogenic peptides | 214 | 56 |
| AIP          | Anti-inflammatory peptides | 3355 | 839 |
| AOX          | Anxiodant peptide | 2924 | 730 |
| QSP          | Quorum sensing peptides | 400 | 40 |
| APM          | Anticancer_peptide_main | 1378 | 344 |
| TTA          | Tumor_T_cell_antigens | 788 | 197 |
| BBB          | Blood_brain_barrier_penetrating_peptides | 652 | 198 |
| CPP          | Cell_penetrating_peptide | 740 | 184 |
| TOX          | Toxicity | 4380 | 1096 |
| SBP          | Surface-binding peptides | 160 | 48 |
| KCR          | Lysine crotonylation | 13950 | 5978 |
| KGY          | Lysine Glycation | 7146 | 400 |
| STL          | Phosphorylation | 8616 | 2158 |

### 2.2 Data Download
Complete training and test sets for 16 downstream tasks are available at:  
[task](https://github.com/zhangzhangleilei/PepLLM/tree/main/data/task)

## 3. Pre-training
### 3.1 Environment
PepLLM's pre-training was completed on Huawei Ascend 910B.The specific environment is as follows:
**Environment Installation**:
  The complete Conda environment configuration file (optimized for Ascend 910B) is available at: https://github.com/zhangzhangleilei/PepLLM/blob/main/environment_ascend.yml  
  To set up the environment, run the following commands:
  ```bash
  # Clone the repository
  git clone https://github.com/zhangzhangleilei/PepLLM.git
  cd PepLLM
  
  # Create and activate the Conda environment
  conda env create -f environment_ascend.yml
  conda activate PepLLM

  # Verify the environment (check Ascend compatibility)
  python -c "
  import mindspore as ms
  from mindspore import context
  context.set_context(device_target='Ascend', device_id=0)
  x = ms.Tensor([1, 2, 3], ms.float32)
  print(f'MindSpore version: {ms.__version__}')
  print(f'Ascend device initialized: {context.get_context(\"device_target\") == \"Ascend\"}')
  "
 ```
### 3.2 Code
The pre-training code for PepLLM is available in the [pretrain](https://github.com/zhangzhangleilei/PepLLM/tree/main/pretrain) directory of this repository.The main training script is ms_run.py.

To start pre-training, follow these steps:
 ```bash
Log in to the Huawei Ascend platform.
Select Submit Training Job.
Set the execution script to pretrain/ms_run.py.
Configure the dataset, output directory, and resource parameters as required.
Submit the job to start pre-training.
 ```

## 4. Fine-tuning
We extract the output from the last layer of the model as the feature representation, and perform downstream fine-tuning based on the extracted representation.

For example:
Taking AMP as an example, use the following command to complete fine-tuning:
```bash
python fintune/fintune.py --folder_path ./fintune/SBP/ --index 13B --model_type CNN --bts 32 --lr 1e-04 --kfold 5 --epoch 100 --title _bts32_lr1e04_kf5_epoch100_in_channels_1_out_channels_32_kernel_size_3
 ```
**Fine-tuning Parameter Explanations**

| Parameter | Description | Default Value |
|-----------|-------------|---------------|
| `folder_path` | Path to the folder containing train/test feature files | `./fintune/SBP/` |
| `index` | Feature name identifier (model representation version) | `13B` |
| `model_type` | Downstream model architecture | `CNN` (options: `ANN`, `CNN`, `TEXT-CNN`) |
| `bts` | Training batch size | `32` |
| `lr` | Learning rate for optimizer | `1e-04` |
| `kfold` | Number of folds for K-fold cross-validation | `5` |
| `epoch` | Total training epochs | `100` |
| `title` | Suffix for saving model and result files | `_bts32_lr1e04_kf5_epoch100_in_channels_1_out_channels_32_kernel_size_3` |

**Fine-tuned Models**

We provide the **best fine-tuned models** for 16 downstream tasks, which can be obtained from the [**`model/`**](https://github.com/zhangzhangleilei/PepLLM/tree/main/model) directory in this repository.

## 5. Contact
If you have any questions, suggestions, or issues while using the project, please feel free to leave us a message or contact us via email.

Email: zhangleilei0327@163.com
