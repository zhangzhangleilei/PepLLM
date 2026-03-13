import numpy as np
import random
import mindspore
from mindspore import Tensor

AA_dict = {
    'start': 1,
    'end': 2,
    'unknown': 0,
    'padding': 3,
    'A': 4, 'C': 5, 'D': 6, 'E': 7, 'F': 8, 'G': 9, 'H': 10, 'I': 11, 'K': 12, 'L': 13,
    'M': 14, 'N': 15, 'P': 16, 'Q': 17, 'R': 18, 'S': 19, 'T': 20, 'V': 21, 'W': 22,
    'Y': 23, 'U': 24, 'B': 25, 'Z': 26, 'X': 27
}
ppcali = {
    'A': [0.070781, 0.036271, 2.042, 0.083272, 0.69089, 0.15948, -0.80893, 0.24698, 0.86525, 0.68563, -0.24665,
          0.61314, -0.53343, -0.50878, -1.3646, 2.2679, -1.5644, -0.75043, -0.65875],
    'C': [0.61013, -0.93043, -0.85983, -2.2704, 1.5877, -2.0066, -0.30314, 1.2544, -0.2832, -1.2844, -0.73449,
          -0.11235, -0.41152, -0.0050164, 0.28307, 0.20522, -0.021084, -0.15627, -0.32689],
    'D': [-1.3215, 0.24063, -0.032754, -0.37863, 1.2051, 1.0001, 2.1827, 0.19212, -0.60529, 0.37639, -0.46451,
          -0.46788, 1.4077, -2.1661, 0.72604, -0.12332, -0.8243, -0.082989, 0.053476],
    'E': [-0.87713, 1.4905, 1.0755, 0.35944, 1.567, 0.41365, 1.0944, 0.72634, -0.74957, 0.038939, 0.075057,
          0.78637, -1.4543, 1.6667, -0.097439, -0.24293, 1.7687, 0.36174, -0.11585],
    'F': [1.3557, -0.10336, -0.4309, 0.41269, -0.083356, 0.83783, 0.095381, -0.65222, -0.3119, 0.43293, -1.0011,
          -0.66855, -0.10242, 1.2066, 2.6234, 1.9981, -0.25016, 0.71979, 0.21569],
    'G': [-1.0818, -2.1561, 0.77082, -0.92747, -1.0748, 1.7997, -1.3708, 1.279, -1.2098, 0.46065, 0.43076,
          0.20037, -0.2302, 0.2646, 0.57149, -0.68432, 0.19341, -0.061606, -0.08071],
    'H': [-0.050161, 0.69246, -0.88397, -0.64601, 0.24622, 0.10487, -1.1317, -2.3661, -0.89918, 0.46391,
          -0.62359, 2.5478, -0.34737, -0.52062, 0.17522, -0.88648, -0.4755, 0.023187, -0.28261],
    'I': [1.4829, -0.46435, 0.50189, 0.55724, -0.51535, -0.29914, 0.97236, -0.15793, -0.98246, -0.54347,
          0.97806, 0.37577, 1.618, 0.62323, -0.59359, -0.35483, -0.085017, 0.55825, -2.7542],
    'K': [-0.85344, 1.529, 0.27747, 0.32993, -1.1786, -0.16633, -1.0459, 0.44621, 0.41027, -2.5318, 0.91329,
          0.53385, 0.61417, -1.111, 1.1323, 0.95105, 0.76769, -0.016115, 0.054995],
    'L': [1.2857, 0.039488, 1.5378, 0.87969, -0.21419, 0.40389, -0.20426, -0.14351, 0.61024, -1.1927, -2.2149,
          -0.84248, -0.5061, -0.48548, 0.10791, -2.1503, -0.12006, -0.60222, 0.26546],
    'M': [1.137, 0.64388, 0.13724, -0.2988, 1.2288, 0.24981, -1.6427, -0.75868, -0.54902, 1.0571, 1.272,
          -1.9104, 0.70919, -0.93575, -0.6314, -0.079654, 1.634, -0.0021923, 0.49825],
    'N': [-1.084, -0.176, -0.47062, -0.92245, -0.32953, 0.74278, 0.34551, -1.4605, 0.25219, -1.2107, -0.59978,
          -0.79183, 1.3268, 1.9839, -1.6137, 0.5333, 0.033889, -1.0331, 0.83019],
    'P': [-1.1823, -1.6911, -1.1331, 3.073, 1.1942, -0.93426, -0.72985, -0.042441, -0.19264, -0.21603, -0.1239,
          0.054016, 0.15241, -0.019691, -0.20543, 0.10206, 0.07671, -0.081968, 0.20348],
    'Q': [-0.57747, 0.97452, -0.077547, -0.0033488, 0.17184, -0.52537, -0.27362, -0.1366, 0.2057, -0.013066,
          1.8834, -1.2736, -0.84991, 1.0445, 0.69027, -1.2866, -2.6776, 0.1683, 0.086105],
    'R': [-0.62245, 1.545, -0.61966, 0.19057, -1.7485, -1.3909, -0.47526, 1.3938, -0.84556, 1.7344, -1.6516,
          -0.52678, 0.6791, 0.24374, -0.62551, -0.0028271, -0.053884, 0.14926, -0.17232],
    'S': [-0.86409, -0.77147, 0.38542, -0.59389, -0.53313, -0.47585, 0.31966, -0.89716, 1.8029, 0.26431,
          -0.23173, -0.37626, -0.47349, -0.42878, -0.47297, -0.079826, 0.57043, 3.2057, -0.18413],
    'T': [-0.33027, -0.57447, 0.18653, -0.28941, -0.62681, -1.0737, 0.80363, -0.59525, 1.8786, 1.3971, 0.63929,
          0.21281, -0.067048, 0.096271, 1.323, -0.36173, 1.2261, -2.2771, -0.65412],
    'V': [1.1675, -0.61554, 0.95405, 0.11662, -0.74473, -1.1482, 1.1309, 0.12079, -0.77171, 0.18597, 0.93442,
          1.201, 0.3826, -0.091573, -0.31269, 0.074367, -0.22946, 0.24322, 2.9836],
    'W': [1.1881, 0.43789, -1.7915, 0.138, 0.43088, 1.6467, -0.11987, 1.7369, 2.0818, 0.33122, 0.31829, 1.1586,
          0.67649, 0.30819, -0.55772, -0.54491, -0.17969, 0.24477, 0.38674],
    'Y': [0.54671, -0.1468, -1.5688, 0.19001, -1.2736, 0.66162, 1.1614, -0.18614, -0.70654, -0.43634, 0.44775,
          -0.71366, -2.5907, -1.1649, -1.1576, 0.66572, 0.21019, -0.61016, -0.34844],
    'X': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
}
flexibility = {
    'A': [0.25], 'C': [0.208], 'D': [0.875], 'E': [0.833], 'F': [0.042], 'G': [1], 'H': [0.083],
    'I': [0.667], 'K': [0.708], 'L': [0.292], 'M': [0.], 'N': [0.667], 'P': [0.875], 'Q': [0.792],
    'R': [0.958], 'S': [0.875], 'T': [0.583], 'V': [0.375], 'W': [0.042], 'Y': [0.5],
    'X': [0]
}


class PetDataset():
    def __init__(self, sequences, max_len=64, max_len_phy=1024, mask_rate=0.10):
        self.sequences = sequences
        self.max_len = max_len
        self.mask_rate = mask_rate
        self.max_len_phy = max_len_phy

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        encoded_seq = self.encode_sequence(sequence)
        encoded_seq = self.pad_or_truncate(encoded_seq, self.max_len, AA_dict['padding'])

        phy = self.get_phy(sequence)
        phy = self.pad_or_truncate(phy, self.max_len_phy, AA_dict['padding'])
        attention_mask, label_mask = self.create_mask(encoded_seq)
        token = Tensor(encoded_seq, dtype=mindspore.int32)
        phy_tensor = Tensor(phy, dtype=mindspore.float32)
        attention_mask_tensor = Tensor(attention_mask, dtype=mindspore.float32)
        return token, phy_tensor, attention_mask_tensor, label_mask

    def create_mask(self, sequence):
        pad_mask = np.ones_like(sequence)
        pad_mask = pad_mask * (sequence != 3)
        attention_mask = np.ones_like(sequence)
        for i in range(self.max_len):
            attention_mask[i] = (random.random() < self.mask_rate)
        attention_mask = (attention_mask + pad_mask) == 2
        label_mask = (pad_mask - attention_mask) == 1
        return attention_mask.astype(np.float32), label_mask

    def pad_or_truncate(self, sequence, max_len, pad_value):
        if len(sequence) > max_len:
            return sequence[:max_len]
        else:
            return sequence + [pad_value] * (max_len - len(sequence))

    def encode_sequence(self, sequence):
        encoded = [AA_dict['start']]
        for aa in sequence:
            encoded.append(AA_dict.get(aa, AA_dict['unknown']))
        encoded.append(AA_dict['end'])
        return encoded

    def get_phy(self, amino_acid):
        encoding = [AA_dict['start']]
        for aa in amino_acid:
            aaa = aa if aa in ppcali and aa in flexibility else 'X'
            encoding.extend(ppcali[aaa] + flexibility[aaa])
        encoding.append(AA_dict['end'])
        return encoding


class PetDataset_test():
    def __init__(self, data, max_len=64, max_len_phy=1024):
        self.data = data
        self.max_len = max_len
        self.max_len_phy = max_len_phy

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sequence, label = self.data[idx]
        encoded_seq = self.encode_sequence(sequence)
        encoded_seq = self.pad_or_truncate(encoded_seq, self.max_len, AA_dict['padding'])

        phy = self.get_phy(sequence)
        phy = self.pad_or_truncate(phy, self.max_len_phy, AA_dict['padding'])

        model_input = {
            'token': Tensor(encoded_seq, dtype=mindspore.int32),
            'phy': Tensor(phy, dtype=mindspore.float32)
        }

        label = Tensor(np.array([label], dtype=np.float32), dtype=mindspore.float32)
        return model_input, label

    def encode_sequence(self, sequence):
        encoded = [AA_dict['start']]
        for aa in sequence:
            encoded.append(AA_dict.get(aa, AA_dict['unknown']))
        encoded.append(AA_dict['end'])
        return encoded

    def get_phy(self, amino_acid):
        encoding = [AA_dict['start']]
        for aa in amino_acid:
            aaa = aa if aa in ppcali and aa in flexibility else 'X'
            encoding.extend(ppcali[aaa] + flexibility[aaa])
        encoding.append(AA_dict['end'])
        return encoding

    def pad_or_truncate(self, sequence, max_len, pad_value):
        if len(sequence) > max_len:
            return sequence[:max_len]
        else:
            return sequence + [pad_value] * (max_len - len(sequence))
