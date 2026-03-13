from md_model import *
from md_config import *
from md_dataset import *
from md_callback import LossCallBack

import traceback
import os
import argparse
import pandas as pd
import random
import numpy as np

import mindspore
import mindspore as ms
from mindspore import context, nn, Model
from mindspore.communication import init, get_rank, get_group_size
from mindspore.train.callback import LossMonitor, TimeMonitor, ModelCheckpoint, CheckpointConfig
import mindspore.ops as ops
from mindspore import Tensor

import gc

os.environ['PYTHONWARNINGS'] = 'ignore:semaphore_tracker:UserWarning'

def check_environment():
    print("===== Environment Check =====")
    print(f"DEVICE_ID: {os.getenv('DEVICE_ID')}")
    print(f"RANK_SIZE: {os.getenv('RANK_SIZE')}")
    print(f"HCCL_WHITELIST_DEVICE: {os.getenv('HCCL_WHITELIST_DEVICE')}")
    try:
        os.system("npu-smi info")
    except:
        print("WARNING: npu-smi command not found")

check_environment()

class MaskedCrossEntropyLoss(nn.LossBase):
    def __init__(self, reduction='mean'):
        super(MaskedCrossEntropyLoss, self).__init__(reduction)
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')
        self.reduce_mean = ops.ReduceMean()
        self.cast = ops.Cast()

    def construct(self, logits, labels):
        loss = self.ce_loss(logits.view(-1, logits.shape[-1]),
                            labels.view(-1))
        loss = loss.view(*labels.shape)
        valid_mask = self.cast(labels != 3, ms.float32)
        masked_loss = loss * valid_mask
        sum_loss = ops.ReduceSum()(masked_loss)
        num_valid = ops.ReduceSum()(valid_mask) + 1e-6
        mean_loss = sum_loss / num_valid
        return mean_loss

def load_data_in_chunks(data_url, chunk_size=args.chunk_size):
    try:
        local_data = []
        with open(data_url, 'r') as file:
            file.readline()
            for line in file:
                local_data.append(line.strip())
                if len(local_data) >= chunk_size:
                    yield local_data
                    local_data = []
            if local_data:
                yield local_data
    except Exception as e:
        print(f"Data error: {str(e)}")
        raise

class CustomWithLossCell(nn.Cell):
    def __init__(self, model, criterion):
        super(CustomWithLossCell, self).__init__(auto_prefix=False)
        self.model = model
        self.criterion = criterion

    def construct(self, masked_tokens, ppcali_info, attention_mask, label_mask):
        output = self.model(masked_tokens, ppcali_info, attention_mask)
        masked_tokens = masked_tokens.view(-1)
        loss = self.criterion(output, masked_tokens)
        loss = loss * label_mask
        loss = loss.sum() / label_mask.sum()
        return loss

class CustomCheckpoint:
    def __init__(self, save_path_template):
        self.save_path_template = save_path_template

    def save(self, model, optimizer, current_step, chunk_idx, rank_id):
        if rank_id != 0:
            return

        param_list = []
        for name, param in model.parameters_dict().items():
            param_list.append({'name': f'model.{name}', 'data': param})

        for name, param in optimizer.parameters_dict().items():
            param_list.append({'name': f'optimizer.{name}', 'data': param})

        param_list.append({
            'name': 'current_step',
            'data': Tensor(current_step, ms.int32)
        })
        param_list.append({
            'name': 'chunk_idx',
            'data': Tensor(chunk_idx, ms.int32)
        })

        path = self.save_path_template.format(chunk_idx)
        ms.save_checkpoint(param_list, path)
        print(f"Rank {rank_id} - Saved checkpoint: {path}")
        return path

    @staticmethod
    def load(path, model, optimizer):
        param_dict = ms.load_checkpoint(path)

        model_params = {}
        for key in list(param_dict.keys()):
            if key.startswith('model.'):
                model_params[key[6:]] = param_dict.pop(key)

        optimizer_params = {}
        for key in list(param_dict.keys()):
            if key.startswith('optimizer.'):
                optimizer_params[key[10:]] = param_dict.pop(key)

        ms.load_param_into_net(model, model_params)
        ms.load_param_into_net(optimizer, optimizer_params)

        current_step = param_dict['current_step'].asnumpy().item()
        chunk_idx = param_dict['chunk_idx'].asnumpy().item()

        return current_step, chunk_idx

def train_single_process(args):
    os.environ['HCCL_CONNECT_TIMEOUT'] = "3600"
    os.environ['MS_MAX_TENSOR_SIZE'] = '3000000'
    init()
    rank_id = get_rank()
    rank_size = get_group_size()

    print(f"NPU {rank_id} ready | Total {rank_size} devices")
    model = PepDeBERTa(vocab_size=config.vocab_size, prop_dim=config.prop_dim, num_layers=config.num_layers)

    criterion = MaskedCrossEntropyLoss()
    optimizer = nn.Adam(model.trainable_params(), learning_rate=config.learning_rate)

    net_with_loss = CustomWithLossCell(model, criterion)
    net = Model(net_with_loss, optimizer=optimizer, amp_level="O3")

    checkpoint_manager = CustomCheckpoint(
        save_path_template=os.path.join(args.save_url_checkpoint, 'checkpoint_{}.ckpt')
    )
    final_checkpoint_path = os.path.join(args.save_url, 'final_model.ckpt')

    current_step = 0
    start_chunk_idx = 0

    if args.resume and rank_id == 0:
        try:
            latest_checkpoint = max(
                [f for f in os.listdir(args.save_url_checkpoint) if f.startswith('checkpoint_')],
                key=lambda x: int(x.split('_')[1].split('.')[0])
            )
            current_step, start_chunk_idx = checkpoint_manager.load(
                os.path.join(args.save_url_checkpoint, latest_checkpoint),
                model,
                optimizer
            )
            print(f"Resumed training from chunk {start_chunk_idx}, step {current_step}")
        except:
            print("No valid checkpoint found, starting from scratch")

    num = int(args.chunk_size / args.batch_size)
    total_chunks = sum(1 for _ in load_data_in_chunks(args.data_url))
    lr_scheduler = nn.CosineDecayLR(
        min_lr=0.000000001,
        max_lr=config.learning_rate,
        decay_steps=args.epochs * total_chunks * num
    )

    try:
        from tqdm import tqdm
        for chunk_idx, chunk in enumerate(tqdm(load_data_in_chunks(args.data_url))):
            if chunk_idx < start_chunk_idx:
                continue
            print(f"Chunk {chunk_idx} training start | Rank {rank_id}")

            dataset = PetDataset(chunk, max_len=config.maxlen, max_len_phy=config.max_len_phy,
                                 mask_rate=config.maskprob)
            print(f"[Rank {rank_id}] Chunk {chunk_idx} - Raw samples in PetDataset: {len(dataset)}")

            train_ds = ms.dataset.GeneratorDataset(
                dataset,
                column_names=['token', 'phy', 'attention_mask', 'label_mask'],
                num_shards=rank_size,
                shard_id=rank_id
            ).batch(args.batch_size, drop_remainder=True)

            dynamic_lr = lr_scheduler(Tensor(current_step, ms.float32))
            optimizer.learning_rate = dynamic_lr
            print("start")

            callbacks = [
                TimeMonitor(),
                LossCallBack(
                    dataset_size=len(train_ds),
                    local_rank=rank_id,
                    device_num=rank_size,
                    per_print_times=1,
                    has_trained_step=current_step,
                    is_last_stage=True
                ),
            ]
            try:
                net.train(args.epochs, train_ds, callbacks=callbacks, dataset_sink_mode=False)
            except Exception as e:
                traceback.print_exc()

            current_step += len(train_ds) * args.epochs
            checkpoint_manager.save(model, optimizer, current_step, chunk_idx, rank_id)
            if rank_id == 0:
                previous_chunk_idx = chunk_idx - 1
                previous_checkpoint = os.path.join(args.save_url_checkpoint, f"checkpoint_{previous_chunk_idx}.ckpt")

                if previous_chunk_idx >= 0 and previous_chunk_idx >= start_chunk_idx:
                    try:
                        if os.path.exists(previous_checkpoint):
                            if not os.access(previous_checkpoint, os.W_OK):
                                os.chmod(previous_checkpoint, 0o755)
                                print(f"[Force Authorization] Granted delete permission for {previous_checkpoint}")

                            os.remove(previous_checkpoint)
                            print(f"[Delete Success] Removed previous checkpoint: {previous_checkpoint}")
                        else:
                            print(f"[No Delete Needed] Previous checkpoint does not exist: {previous_checkpoint}")
                    except PermissionError:
                        print(f"[Delete Failed] Insufficient permissions! Cannot delete {previous_checkpoint} (try manual authorization)")
                    except FileNotFoundError:
                        print(f"[Delete Failed] File not found: {previous_checkpoint}")
                    except Exception as e:
                        print(f"[Delete Failed] Unknown error: {str(e)} (error type: {type(e).__name__})")
                else:
                    print(f"[Skip Delete] Previous chunk (idx={previous_chunk_idx}) not trained or does not exist, no need to delete")
            
            del train_ds, dataset
            gc.collect()

        if rank_id == 0:
            ms.save_checkpoint(model, final_checkpoint_path)
            print(f"Final model saved to: {final_checkpoint_path}")

    except Exception as e:
        print(f"[Rank {rank_id}] Training error: {str(e)}")
        raise

if __name__ == "__main__":
    config = Config()
    os.makedirs(args.save_url, exist_ok=True)
    os.makedirs(args.save_url_checkpoint, exist_ok=True)
    train_single_process(args)