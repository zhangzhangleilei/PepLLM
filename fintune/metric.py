import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_curve, auc, balanced_accuracy_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import pearsonr, spearmanr, kendalltau
from torch.utils.data import Dataset


class Meter:
    def __init__(self):
        self.y_score = []
        self.y_true = []

    def update(self, y_score, y_true):
        self.y_score.append(y_score)
        self.y_true.append(y_true)

    def gather(self):
        self.y_score = np.concatenate(self.y_score, axis=0)
        self.y_true = np.concatenate(self.y_true, axis=0)

    def calculate_cmat(self):
        y_pred = np.where(self.y_score > 0.5, 1, 0)
        tn, fp, fn, tp = confusion_matrix(self.y_true, y_pred, labels=[0, 1]).ravel()
        return tn, fp, fn, tp

    @staticmethod
    def calculate_se(tn, fp, fn, tp):
        return tp / (tp + fn)

    @staticmethod
    def calculate_sp(tn, fp, fn, tp):
        return tn / (tn + fp)

    @staticmethod
    def calculate_pre(tn, fp, fn, tp):
        return tp / (tp + fp)

    @staticmethod
    def calculate_acc(tn, fp, fn, tp):
        return (tp + tn) / (tn + fp + fn + tp)

    @staticmethod
    def calculate_mcc(tn, fp, fn, tp):
        return (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    @staticmethod
    def calculate_f1(tn, fp, fn, tp):
        return (2 * tp) / (2 * tp + fp + fn)

    def calculate_auc_roc(self):
        return roc_auc_score(self.y_true, self.y_score)

    def calculate_auc_prc(self):
        precision, recall, _ = precision_recall_curve(self.y_true, self.y_score, pos_label=1)
        return auc(recall, precision)

    def calculate_bacc(self):
        y_pred = np.where(self.y_score > 0.5, 1, 0)
        return balanced_accuracy_score(self.y_true, y_pred)

    def calculate_rmse(self):
        return np.sqrt(mean_squared_error(self.y_score, self.y_true))

    def calculate_pearson(self):
        y_true = self.y_true.squeeze()
        y_pred = self.y_score.squeeze()
        return pearsonr(y_pred, y_true)[0]

    def calculate_sper(self):
        return spearmanr(self.y_score, self.y_true)[0]

    def calculate_rank(self):
        return kendalltau(self.y_score, self.y_true)[0]

    def calculate_r2(self):
        return r2_score(self.y_score, self.y_true)

    def calculate_mae(self):
        return mean_absolute_error(self.y_score, self.y_true)

    def compute_metric(self, task_type, metric_name):
        res = {}
        if task_type == 'regression':
            for task in metric_name:
                if task == 'rmse':
                    res['rmse'] = self.calculate_rmse()
                if task == 'r2':
                    res['r2'] = self.calculate_r2()
                if task == 'pear':
                    res['pear'] = self.calculate_pearson()
                if task == 'spear':
                    res['spear'] = self.calculate_sper()
                if task == 'rank':
                    res['rank'] = self.calculate_rank()
                if task == 'mae':
                    res['mae'] = self.calculate_mae()

        elif task_type == 'classification':
            tn, fp, fn, tp = self.calculate_cmat()
            for task in metric_name:
                if task == 'se':
                    res['se'] = self.calculate_se(tn, fp, fn, tp)
                if task == 'sp':
                    res['sp'] = self.calculate_sp(tn, fp, fn, tp)
                if task == 'pre':
                    res['pre'] = self.calculate_pre(tn, fp, fn, tp)
                if task == 'acc':
                    res['acc'] = self.calculate_acc(tn, fp, fn, tp)
                if task == 'mcc':
                    res['mcc'] = self.calculate_mcc(tn, fp, fn, tp)
                if task == 'f1':
                    res['f1'] = self.calculate_f1(tn, fp, fn, tp)
                if task == 'auc_roc':
                    res['auc_roc'] = self.calculate_auc_roc()
                if task == 'auc_prc':
                    res['auc_prc'] = self.calculate_auc_prc()
                if task == 'bacc':
                    res['bacc'] = self.calculate_bacc()
        else:
            raise ValueError('Invalid task type')
        return res


class SequenceDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feat = torch.tensor(self.features[idx], dtype=torch.float32)
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return feat, label