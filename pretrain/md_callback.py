
import numpy as np
import logging
from mindspore.train.callback import Callback
import math
import time
class LossCallBack(Callback):
    """
    Monitor the loss in training.
    If the loss in NAN or INF terminating training.
    """

    def __init__(self, dataset_size=-1, local_rank=0, device_num=8, per_print_times=1, has_trained_epoch=0,
                 has_trained_step=0,
                 micro_size=1, is_last_stage=True):
        super(LossCallBack, self).__init__()
        self._dataset_size = dataset_size
        self.local_rank = local_rank
        self.device_num = device_num
        self.has_trained_epoch = has_trained_epoch
        self.has_trained_step = has_trained_step
        self.micro_size = micro_size
        self.is_last_stage = is_last_stage
        self._per_print_times = per_print_times
        self._last_print_time = 0
        print("Load the trained epoch :{} and step: {}".format(has_trained_epoch, has_trained_step), flush=True)

    def on_train_step_end(self, run_context):
        """Print loss after each step"""
        #print("1111")
        #print("dataset_size:",self._dataset_size)
        #print("per_print_times:",self._per_print_times)
        #print("local_rank:",self.local_rank)
        #print("device_num:",self.device_num)
        #print("last_print_time:",self._last_print_time)
        cb_params = run_context.original_args()
        #print("cb_params.cur_step_num:",cb_params.cur_step_num)
        if self._dataset_size > 0 and self.local_rank % self.device_num == 0:
            percent, epoch_num = math.modf(cb_params.cur_step_num /
                                           self._dataset_size)
            if percent == 0:
                epoch_num -= 1
            date = time.asctime(time.localtime(time.time()))
            loss_value = 'no loss for this stage'
            if self.is_last_stage:
                loss_value = cb_params.net_outputs
                if self._per_print_times != 0 and (cb_params.cur_step_num <= self._last_print_time):
                    while cb_params.cur_step_num <= self._last_print_time:
                        self._last_print_time -= \
                            max(self._per_print_times, cb_params.batch_num if cb_params.dataset_sink_mode else 1)

                if self._per_print_times != 0 and (
                        cb_params.cur_step_num - self._last_print_time) >= self._per_print_times:
                    self._last_print_time = cb_params.cur_step_num
                    print("time: {} local_rank: {}, epoch: {}, step: {}, loss is {}".
                          format(date, int(self.local_rank), int(epoch_num) + int(self.has_trained_epoch),
                                 cb_params.cur_step_num + int(self.has_trained_step), loss_value))
