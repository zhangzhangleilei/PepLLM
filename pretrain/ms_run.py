import os
import sys
import argparse
import subprocess
import re
from typing import Dict
import yaml
import logging
import time
from datetime import datetime, timezone, timedelta
import os.path as osp
from threading import Thread
import traceback
import json
import socket

HERE = os.path.abspath(os.path.join(__file__, os.pardir))
print("dir: ", HERE)
DEVICE_ID = int(os.getenv("ASCEND_DEVICE_ID", "0"))
VC_TASK_INDEX = int(os.getenv("VC_TASK_INDEX","0"))
def dict2list(d):
    """Convert a dict to a list of k1, v1, k2, v2, etc."""
    li = []
    for k in d:
        args_key = k if k[:2] == '--' else f'--{k}'
        args_val = d[k]
        if args_val is not None:
            li.extend([args_key, str(args_val)])

    return li

def cmd_exec(cmd, just_print=False, ignore_error=False):
    t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    cmd = cmd.replace("\\\n", '')
    print("\n{}:INFO:{}".format(t, cmd), flush=True)
    if not just_print:
        result = os.system(cmd)
        if result != 0:
            if ignore_error:
                print(f"[warnning]: {cmd} excute error, will ignored it")
                return
            raise RuntimeError(f"{cmd} excute error")
 
def query_host_ip(host_addr):
    try:
        ip = socket.gethostbyname(host_addr)
    finally:
        return ip
 
def run():
    if DEVICE_ID == 0:
        args = sys.argv[1:]
        arg_list = [f"{arg}" for arg in args]
        arg_string = ' '.join(arg_list)
        num_nodes = int(os.environ['MA_NUM_HOSTS']) if 'MA_NUM_HOSTS' in os.environ else 1
        worker_num = num_nodes * int(os.getenv("GPUS_PER_NODE", "8"))
        ip_addr = os.getenv('VC_WORKER_HOSTS').split(',')
        print("host names:", ip_addr)
        print(os.environ)
        ip_addr_list = []
        for i in ip_addr:
            host_addr_ip = query_host_ip(i)
            ip_addr_list.append(host_addr_ip)
        print("ip address list:", ip_addr_list)
        master_addr = ip_addr_list[0]
        node_rank = int(os.environ['RANK_AFTER_ACC']) if 'RANK_AFTER_ACC' in os.environ else int(
                os.environ['VC_TASK_INDEX']) if num_nodes > 1 else 0
        os.environ['WORLD_SIZE'] = str(int(os.getenv("GPUS_PER_NODE", "8")) * num_nodes)
        print(f"=======> {sys.argv}", flush=True)
        
        #os.environ['HCCL_IF_IP'] = ip_addr_list[node_rank]
        os.environ.pop("RANK_TABLE_FILE", None)
        os.environ.pop("CPU_AFFINITY", None)
        #os.environ['ASCEND_HOME_PATH'] = "/usr/local/Ascend/ascend-toolkit/latest/"
        #os.environ['GLOG_v'] = "1"
    
        log_dir = os.path.join("/home/ma-user/modelarts/outputs/save_url_0/", "msrun_log")
        distributed_args = {
            "--local_worker_num": os.getenv("GPUS_PER_NODE", "8"),
            "--worker_num": worker_num,
            "--node_rank": node_rank,
            "--master_addr": master_addr,
            "--master_port": 8899,
            "--log_dir": log_dir,
            "--join": True,
            "--tail_worker_log":"0",
            "--node_rank":VC_TASK_INDEX
					
        }
        cmd = ['msrun']
        cmd += dict2list(distributed_args)
        cmd.append(os.path.join(HERE, "md_train.py"))
        cmd.extend(arg_list)
        s_cmd = " ".join(cmd).replace("--", "\\\n--")
        print(f'start cmd: {s_cmd}', flush=True)
        now = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8)))
        print(f"{now} >>> start run")
        cmd_exec(s_cmd)

 
 
if __name__ == "__main__":
    run()
