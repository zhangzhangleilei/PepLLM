import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
import pandas as pd
import os
import numpy as np
import logging
from metric import *
from model import *
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(seed=42)

def train_model(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        output = outputs.squeeze(1)
        labels = labels.float()

        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(train_loader)

def evaluate_model(model, test_loader, device, task_type='classification', metric_names=None):
    model.eval()
    meter = Meter()
    if metric_names is None:
        metric_names = ['acc', 'bacc', 'se', 'sp','mcc', 'auc_roc', 'pre', 'f1', 'auc_prc']

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            y_score = outputs.cpu().numpy()
            y_true = labels.cpu().numpy().reshape(-1, 1)
            meter.update(y_score, y_true)

    meter.gather()
    metrics = meter.compute_metric(task_type, metric_names)
    y_pred = np.argmax(meter.y_score, axis=1) if meter.y_score.shape[1] > 1 else (meter.y_score > 0.5).astype(int).squeeze()
    y_true = meter.y_true.squeeze()
    return metrics, y_pred, y_true

def train_and_evaluate(folder_path, model_type):
    all_test_results = []
    for subfolder in os.listdir(folder_path):
        subfolder_path = os.path.join(folder_path, subfolder)
        if os.path.isdir(subfolder_path):
            logger.info(f"Processing folder: {subfolder_path}")
            train_file = os.path.join(subfolder_path, f'{args.index}_features_train.csv')
            test_file = os.path.join(subfolder_path, f'{args.index}_features_test.csv')

            if not os.path.exists(train_file) or not os.path.exists(test_file):
                logger.warning(f"Missing train or test file in folder {subfolder_path}. Skipping...")
                continue

            train_data = pd.read_csv(train_file, header=0)
            test_data = pd.read_csv(test_file, header=0)

            X_train = train_data.iloc[:, 2:].values
            y_train = train_data.iloc[:, 1].values
            X_test = test_data.iloc[:, 2:].values
            y_test = test_data.iloc[:, 1].values

            test_dataset = SequenceDataset(X_test, y_test)
            test_loader = DataLoader(test_dataset, batch_size=args.bts, shuffle=False)

            model_save_folder = os.path.join(subfolder_path, model_type + args.title)
            os.makedirs(model_save_folder, exist_ok=True)

            if model_type == 'CNN':
                model = CNNModel(input_size=X_train.shape[1], output_size=1)

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = model.to(device)

            criterion = nn.BCELoss()
            optimizer = optim.Adam(model.parameters(), lr=args.lr)

            kf = KFold(n_splits=args.kfold, shuffle=True)
            fold = 0
            train_result_data = []

            for train_index, val_index in kf.split(X_train):
                logger.info(f"Training fold {fold + 1}")
                X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
                y_train_fold, y_val_fold = y_train[train_index], y_train[val_index]

                train_dataset_fold = SequenceDataset(X_train_fold, y_train_fold)
                val_dataset_fold = SequenceDataset(X_val_fold, y_val_fold)

                train_loader_fold = DataLoader(train_dataset_fold, batch_size=args.bts, shuffle=True)
                val_loader_fold = DataLoader(val_dataset_fold, batch_size=args.bts, shuffle=False)

                optimizer = optim.Adam(model.parameters(), lr=args.lr)

                for epoch in range(args.epoch):
                    loss = train_model(model, train_loader_fold, criterion, optimizer, device)
                    logger.info(f"Fold {fold + 1}, Epoch {epoch + 1}, Loss: {loss:.4f}")
                    val_metrics, val_preds, val_labels = evaluate_model(
                        model, val_loader_fold, device,
                        task_type='classification',
                        metric_names=['acc', 'bacc', 'se', 'sp','mcc', 'auc_roc', 'pre', 'f1', 'auc_prc']
                    )

                    val_metrics['folder'] = subfolder
                    val_metrics['fold'] = fold + 1
                    val_metrics['epoch'] = epoch + 1
                    val_metrics['train_loss'] = loss
                    train_result_data.append(val_metrics)

                    if (epoch + 1) % 10 == 0:
                        model_filename = os.path.join(model_save_folder, f'fold{fold}_epoch{epoch + 1}.pkl')
                        torch.save(model.state_dict(), model_filename)

                        test_metrics, test_preds, test_labels = evaluate_model(
                            model, test_loader, device,
                            task_type='classification',
                            metric_names=['acc', 'bacc', 'se', 'sp','mcc', 'auc_roc', 'pre', 'f1', 'auc_prc']
                        )
                        test_metrics['folder'] = subfolder
                        test_metrics['fold'] = fold + 1
                        test_metrics['epoch'] = epoch + 1
                        test_metrics['model_path'] = model_filename
                        all_test_results.append(test_metrics)
                fold += 1

            train_result_df = pd.DataFrame(train_result_data)
            train_result_filename = os.path.join(model_save_folder, 'train_result.csv')
            train_result_df.to_csv(train_result_filename, index=False)

            test_result_df = pd.DataFrame([t for t in all_test_results if t['folder'] == subfolder])
            test_result_filename = os.path.join(model_save_folder, 'test_result_all.csv')
            test_result_df.to_csv(test_result_filename, index=False)

            logger.info(f"Training and evaluation for {subfolder} completed.")
            logger.info(f"Training results saved to: {train_result_filename}")
            logger.info(f"All test results for this folder saved to: {test_result_filename}")

    if all_test_results:
        global_test_result_df = pd.DataFrame(all_test_results)
        global_test_save_path = os.path.join(folder_path, f'all_models_test_results_{args.title}.csv')
        global_test_result_df.to_csv(global_test_save_path, index=False)
        logger.info(f"All models' test results saved to: {global_test_save_path}")
    else:
        logger.warning("No test results generated.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train and evaluate a model on peptide data")
    parser.add_argument('--folder_path', type=str, default="./fintune/SBP/", help="Path to the data folder")
    parser.add_argument('--index', type=str, default="13B", help="Feature name identifier")
    parser.add_argument('--model_type', type=str, default='CNN', choices=['ANN', 'CNN', 'TEXT-CNN'], help="Model type")
    parser.add_argument('--bts', type=int, default=32, help="Batch size")
    parser.add_argument('--lr', type=float, default=1e-04, help="Learning rate")
    parser.add_argument('--kfold', type=int, default=5, help="K-fold cross validation")
    parser.add_argument('--epoch', type=int, default=100, help="Number of epochs")
    parser.add_argument('--title', type=str, default="_bts32_lr1e04_kf5_epoch100_in_channels_1_out_channels_32_kernel_size_3", help="Save title")
    args = parser.parse_args()
    train_and_evaluate(args.folder_path, args.model_type)