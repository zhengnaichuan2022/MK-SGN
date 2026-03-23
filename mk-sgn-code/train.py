#!/usr/bin/env python
from __future__ import print_function

import argparse
import inspect
import os
import pickle
import random
import shutil
import sys
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from collections import OrderedDict
import traceback
from sklearn.metrics import confusion_matrix
import csv
from spikingjelly.activation_based import neuron, layer, functional
import numpy as np
import glob
import torch.nn.functional as F
# torch
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import yaml
from tensorboardX import SummaryWriter
from tqdm import tqdm

import resource
rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (2048, rlimit[1]))

def init_seed(seed):
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def import_class(import_str):
    mod_str, _sep, class_str = import_str.rpartition('.')
    __import__(mod_str)
    try:
        return getattr(sys.modules[mod_str], class_str)
    except AttributeError:
        raise ImportError('Class %s cannot be found (%s)' % (class_str, traceback.format_exception(*sys.exc_info())))

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')


def get_parser():
    # parameter priority: command line > config > default
    parser = argparse.ArgumentParser(
        description='Spatial Temporal Graph Convolution Network')
    parser.add_argument(
        '--work-dir',
        default=os.path.join(_ROOT, 'work_dir', 'ntu60', 'xsub', 'mk-sgn'),
        help='the work folder for storing results')

    parser.add_argument('-model_saved_name', default='')
    parser.add_argument(
        '--config',
        default=os.path.join(_ROOT, 'config', 'nturgbd-cross-subject', 'defaultmmfMK.yaml'),
        help='path to the configuration file')

    # processor
    parser.add_argument(
        '--phase', default='train', help='must be train or test')
    parser.add_argument(
        '--save-score',
        type=str2bool,
        default=False,
        help='if ture, the classification score will be stored')

    # visulize and debug
    parser.add_argument(
        '--seed', type=int, default=1, help='random seed for pytorch')
    parser.add_argument(
        '--log-interval',
        type=int,
        default=100,
        help='the interval for printing messages (#iteration)')
    parser.add_argument(
        '--save-interval',
        type=int,
        default=1,
        help='the interval for storing models (#iteration)')
    parser.add_argument(
        '--save-epoch',
        type=int,
        default=0,
        help='the start epoch to save model (#iteration)')
    parser.add_argument(
        '--eval-interval',
        type=int,
        default=5,
        help='the interval for evaluating models (#iteration)')
    parser.add_argument(
        '--print-log',
        type=str2bool,
        default=True,
        help='print logging or not')
    parser.add_argument(
        '--show-topk',
        type=int,
        default=[1, 5],
        nargs='+',
        help='which Top K accuracy will be shown')

    # feeder
    parser.add_argument(
        '--feeder', default='feeder.feeder', help='data loader will be used')
    parser.add_argument(
        '--num-worker',
        type=int,
        default=16,
        help='the number of worker for data loader')
    parser.add_argument(
        '--train-feeder-args',
        default=dict(),
        help='the arguments of data loader for training')
    parser.add_argument(
        '--test-feeder-args',
        default=dict(),
        help='the arguments of data loader for test')

    # model
    parser.add_argument('--model', default=None, help='the model will be used')
    parser.add_argument('--joint_teacher_model', default=None, help='the model will be used')
    parser.add_argument('--bone_teacher_model', default=None, help='the model will be used')
    parser.add_argument('--multi_model', default=None, help='the model will be used')
    parser.add_argument('--motion_model', default=None, help='the model will be used')
    parser.add_argument('--fusion_model', default=None, help='the model will be used')
    parser.add_argument(
        '--model-args',
        default=dict(),
        help='the arguments of model')
    parser.add_argument(
        '--weights',
        default="",
        help='the weights for network initialization')
    parser.add_argument(
        '--Jonit_weights',
        default="",
        help='checkpoint for joint-stream CTR-GCN teacher')
    parser.add_argument(
        '--Bone_weights',
        default="",
        help='checkpoint for bone-stream CTR-GCN teacher')
    parser.add_argument(
        '--Multi_weights',
        default="",
        help='checkpoint for multi (joint+bone) CTR-GCN teacher')
    parser.add_argument(
        '--Motion_weights',
        default="",
        help='checkpoint for motion-stream CTR-GCN teacher')
    parser.add_argument(
        '--fusion_weights',
        default="",
        help='the motion_weights for multi teacher')  
    
    parser.add_argument(
        '--logit_label_dir',
        default="data/distill/logit_label",
        help='directory for teacher logits (optional)')
    parser.add_argument(
        '--logit_label',
        default="data/distill/soft_labels.pth",
        help='path to cached soft labels (.pth)')
    parser.add_argument(
        '--features',
        default="data/distill/feature.pth",
        help='path to cached intermediate features for layer-wise KD')
    parser.add_argument(
        '--feature_dir',
        default="data/distill/feature",
        help='directory for intermediate features (optional)')

    parser.add_argument(
        '--ignore-weights',
        type=str,
        default=[],
        nargs='+',
        help='the name of weights which will be ignored in the initialization')

    # optimex_nesterov
    parser.add_argument(
        '--base-lr', type=float, default=0.01, help='initial learning rate')
    
    parser.add_argument(
        '--ex_base_lr', type=float, default=0.01, help='initial learning rate')
    
    parser.add_argument(
        '--step',
        type=int,
        default=[20, 40, 60],
        nargs='+',
        help='the epoch where optimizer reduce the learning rate')
    parser.add_argument(
        '--device',
        type=int,
        default=0,
        nargs='+',
        help='the indexes of GPUs for training or testing')
    parser.add_argument('--optimizer', default='SGD', help='type of optimizer')
    parser.add_argument('--ex_optimizer', default='SGD', help='type of optimizer')

    parser.add_argument(
        '--nesterov', type=str2bool, default=False, help='use nesterov or not')
    parser.add_argument(
        '--ex_nesterov', type=str2bool, default=False, help='use nesterov or not')
    

    parser.add_argument(
        '--batch-size', type=int, default=256, help='training batch size')
    parser.add_argument(
        '--test-batch-size', type=int, default=256, help='test batch size')
    parser.add_argument(
        '--start-epoch',
        type=int,
        default=0,
        help='start training from which epoch')
    parser.add_argument(
        '--num-epoch',
        type=int,
        default=80,
        help='stop training in which epoch')
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=0.0005,
        help='weight decay for optimizer')
    parser.add_argument(
        '--ex_weight-decay',
        type=float,
        default=0.0005,
        help='weight decay for optimizer')
    parser.add_argument(
        '--lr-decay-rate',
        type=float,
        default=0.1,
        help='decay rate for learning rate')
    parser.add_argument(
        '--ex_lr-decay-rate',
        type=float,
        default=0.1,
        help='decay rate for learning rate')    
    
    parser.add_argument('--warm_up_epoch', type=int, default=0)
    parser.add_argument('--T', default= 10, type =int)

    # Paper Eq.(25)(32): L = γ1 L_task + γ2 L_sdk + γ3 L_fkd (L_fkd not wired here; set γ3=0 in extensions)
    parser.add_argument(
        '--gamma1', type=float, default=1.0,
        help='weight for L_task (cross-entropy on hard labels)')
    parser.add_argument(
        '--gamma2', type=float, default=1.0,
        help='weight for L_sdk (MSE between student logits and multimodal soft labels y_mm)')
    parser.add_argument(
        '--alpha-joint', dest='alpha_joint', type=float, default=0.25,
        help='alpha for joint-stream teacher logits y^j')
    parser.add_argument(
        '--alpha-bone', dest='alpha_bone', type=float, default=0.25,
        help='alpha for bone-stream teacher logits y^b')
    parser.add_argument(
        '--alpha-joint-motion', dest='alpha_joint_motion', type=float, default=0.25,
        help='alpha for joint-motion stream (multi_model branch) y^jm')
    parser.add_argument(
        '--alpha-bone-motion', dest='alpha_bone_motion', type=float, default=0.25,
        help='alpha for bone-motion stream (motion_model branch) y^bm')

    return parser


class Processor():
    """ 
        Processor for Skeleton-based Action Recgnition
    """

    def __init__(self, arg):
        self.arg = arg
        self.save_arg()

        if arg.phase == 'train':
            if not arg.train_feeder_args['debug']:
                arg.model_saved_name = os.path.join(arg.work_dir, 'runs')
                if os.path.isdir(arg.model_saved_name):
                    print('log_dir: ', arg.model_saved_name, 'already exist')
                    answer = input('delete it? y/n:')
                    if answer == 'y':
                        shutil.rmtree(arg.model_saved_name)
                        print('Dir removed: ', arg.model_saved_name)
                        input('Refresh the website of tensorboard by pressing any keys')
                    else:
                        print('Dir not removed: ', arg.model_saved_name)
                self.train_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'train'), 'train')
                self.val_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'val'), 'val')
            else:
                self.train_writer = self.val_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'test'), 'test')
        self.global_step = 0
        # pdb.set_trace()
        self.soft_label_dir = self.arg.logit_label_dir
        self.logit_label = self.arg.logit_label
        self.feature_dir = self.arg.feature_dir
        self.features_by_layer = self.arg.features
        self.load_model()
        

        if self.arg.phase == 'model_size':
            pass
        else:
            self.load_optimizer()
            self.load_ex_optimizer()
            self.load_data()
        self.lr = self.arg.base_lr
        self.best_acc = 0
        self.best_acc_epoch = 0

        self.model = self.model.cuda(self.output_device)
        self.bone_model = self.bone_model.cuda(self.output_device)
        self.joint_model = self.joint_model.cuda(self.output_device)
        self.multi_model = self.multi_model.cuda(self.output_device)
        self.motion_model = self.motion_model.cuda(self.output_device)
        self.fusion_model = self.fusion_model.cuda(self.output_device)
        if type(self.arg.device) is list:
            if len(self.arg.device) > 1:
                self.model = nn.DataParallel(
                    self.model,
                    device_ids=self.arg.device,
                    output_device=self.output_device)
                self.bone_model = nn.DataParallel(
                    self.bone_model,
                    device_ids=self.arg.device,
                    output_device=self.output_device)
                self.joint_model = nn.DataParallel(
                    self.joint_model,
                    device_ids=self.arg.device,
                    output_device=self.output_device)
                self.multi_model = nn.DataParallel(
                    self.multi_model,
                    device_ids=self.arg.device,
                    output_device=self.output_device)
                self.motion_model = nn.DataParallel(
                    self.motion_model,
                    device_ids=self.arg.device,
                    output_device=self.output_device)
                self.fusion_model = nn.DataParallel(
                    self.fusion_model,
                    device_ids=self.arg.device,
                    output_device=self.output_device)

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        self.data_loader = dict()
        if self.arg.phase == 'train':
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=Feeder(**self.arg.train_feeder_args),
                batch_size=self.arg.batch_size,
                shuffle=True,
                num_workers=self.arg.num_worker,
                drop_last=True,
                worker_init_fn=init_seed)
        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=Feeder(**self.arg.test_feeder_args),
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker,
            drop_last=False,
            worker_init_fn=init_seed)

    def load_model(self):
        output_device = self.arg.device[0] if isinstance(self.arg.device, list) else self.arg.device
        self.output_device = output_device
        Model = import_class(self.arg.model)
        Jont_Model = import_class(self.arg.joint_teacher_model)
        Bone_Model = import_class(self.arg.bone_teacher_model)
        Multi_Model = import_class(self.arg.multi_model)
        Motion_Model = import_class(self.arg.motion_model)
        Fusion_Model = import_class(self.arg.fusion_model)
        shutil.copy2(inspect.getfile(Model), self.arg.work_dir)
        self.model = Model(**self.arg.model_args)
        self.joint_model=Jont_Model(**self.arg.model_args)
        self.bone_model=Bone_Model(**self.arg.model_args)
        self.multi_model = Multi_Model(**self.arg.model_args)
        self.motion_model = Motion_Model(**self.arg.model_args)
        self.fusion_model = Fusion_Model(channel=128,num_branches=1,Times=4)

        if os.path.exists(self.logit_label):
            self.logit_labels = torch.load(self.logit_label)
        else:
            self.logit_labels = None

        if os.path.exists(self.features_by_layer):
            self.features_by_layer = torch.load(self.features_by_layer)
        else:
            self.features_by_layer = None
        self.loss = nn.CrossEntropyLoss().cuda(output_device)
        self.distill_loss = nn.MSELoss(reduction='mean').cuda(output_device)
        self.distill_loss_fuse = nn.MSELoss(reduction='mean').cuda(output_device)
        if self.arg.Jonit_weights:
            self.print_log('Load weights from {}.'.format(self.arg.Jonit_weights))
            if '.pkl' in self.arg.Jonit_weights:
                with open(self.arg.Jonit_weights, 'rb') as f:
                    Jonit_weights = pickle.load(f)
            else:
                Jonit_weights = torch.load(self.arg.Jonit_weights)
            Jonit_model_state_dict = self.joint_model.state_dict()
            Jonit_weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in Jonit_weights.items() if k.split('module.')[-1] in Jonit_model_state_dict])
            self.joint_model.load_state_dict(Jonit_weights)
            self.joint_model.eval()

        if self.arg.Bone_weights:
            self.print_log('Load weights from {}.'.format(self.arg.Bone_weights))
            if '.pkl' in self.arg.Bone_weights:
                with open(self.arg.Bone_weights, 'rb') as f:
                    Bone_weights = pickle.load(f)
            else:
                Bone_weights = torch.load(self.arg.Bone_weights)
            Bone_model_state_dict = self.bone_model.state_dict()
            Bone_weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in Bone_weights.items() if k.split('module.')[-1] in Bone_model_state_dict])
            self.bone_model.load_state_dict(Bone_weights)
            self.bone_model.eval()

        if self.arg.Multi_weights:
            self.print_log('Load weights from {}.'.format(self.arg.Multi_weights))
            if '.pkl' in self.arg.Multi_weights:
                with open(self.arg.Multi_weights, 'rb') as f:
                    Multi_weights = pickle.load(f)
            else:
                Multi_weights = torch.load(self.arg.Multi_weights)
            Multi_model_state_dict = self.multi_model.state_dict()
            Multi_weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in Multi_weights.items() if k.split('module.')[-1] in Multi_model_state_dict])
            self.multi_model.load_state_dict(Multi_weights)
            self.multi_model.eval()

        if self.arg.Motion_weights:
            self.print_log('Load weights from {}.'.format(self.arg.Motion_weights))
            if '.pkl' in self.arg.Motion_weights:
                with open(self.arg.Motion_weights, 'rb') as f:
                    Motion_weights = pickle.load(f)
            else:
                Motion_weights = torch.load(self.arg.Motion_weights)
            Motion_model_state_dict = self.motion_model.state_dict()
            Motion_weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in Motion_weights.items() if k.split('module.')[-1] in Motion_model_state_dict])
            self.motion_model.load_state_dict(Motion_weights)
            self.motion_model.eval()

        if self.arg.fusion_weights:
            self.print_log('Load weights from {}.'.format(self.arg.fusion_weights))
            if '.pkl' in self.arg.fusion_weights:
                with open(self.arg.fusion_weights, 'rb') as f:
                    fusion_weights = pickle.load(f)
            else:
                fusion_weights = torch.load(self.arg.fusion_weights)
            fusion_model_state_dict = self.fusion_model.state_dict()
            fusion_weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in fusion_weights.items() if k.split('module.')[-1] in fusion_model_state_dict])
            self.fusion_model.load_state_dict(fusion_weights)
            self.fusion_model.train()

        if self.arg.weights:
            self.global_step = int(self.arg.weights[:-3].split('-')[-1])
            self.print_log('Load weights from {}.'.format(self.arg.weights))
            if '.pkl' in self.arg.weights:
                with open(self.arg.weights, 'rb') as f:
                    weights = pickle.load(f)
            else:
                weights = torch.load(self.arg.weights)

            model_state_dict = self.model.state_dict()
            weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in weights.items() if k.split('module.')[-1] in model_state_dict])

            keys = list(weights.keys())
            for w in self.arg.ignore_weights:
                for key in keys:
                    if w in key and key in weights:
                        self.print_log('Successfully Removed Weights: {}.'.format(key))
                        weights.pop(key, None)

            try:
                self.model.load_state_dict(weights, strict=False)
            except RuntimeError as e:
                self.print_log('Error loading model weights: {}'.format(e))
                diff = list(set(model_state_dict.keys()).difference(set(weights.keys())))
                print('Can not find these weights:')
                for d in diff:
                    print('  ' + d)


    def load_optimizer(self):
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.arg.base_lr,
                momentum=0.9,
                nesterov=self.arg.nesterov,
                weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.arg.base_lr,
                weight_decay=self.arg.weight_decay)
        else:
            raise ValueError()

        # self.print_log('using warm up, epoch: {}'.format(self.arg.warm_up_epoch))
    def load_ex_optimizer(self):
        if self.arg.ex_optimizer == 'SGD':
            self.ex_optimizer = optim.SGD(
                self.fusion_model.parameters(),
                lr=self.arg.ex_base_lr,
                momentum=0.9,
                nesterov=self.arg.nesterov,
                weight_decay=self.arg.ex_weight_decay)
        elif self.arg.ex_optimizer == 'Adam':
            self.ex_optimizer = optim.Adam(
                self.fusion_model.parameters(),
                lr=self.arg.ex_base_lr,
                weight_decay=self.arg.weight_decay)
        else:
            raise ValueError()
    def save_arg(self):
        # save arg
        arg_dict = vars(self.arg)
        if not os.path.exists(self.arg.work_dir):
            os.makedirs(self.arg.work_dir)
        with open('{}/config.yaml'.format(self.arg.work_dir), 'w') as f:
            f.write(f"# command line: {' '.join(sys.argv)}\n\n")
            yaml.dump(arg_dict, f)

    def adjust_learning_rate(self, epoch):
        if self.arg.optimizer == 'SGD' or self.arg.optimizer == 'Adam':
            if epoch < self.arg.warm_up_epoch:
                lr = self.arg.base_lr * (epoch + 1) / self.arg.warm_up_epoch
            else:
                lr = self.arg.base_lr * (
                        self.arg.lr_decay_rate ** np.sum(epoch >= np.array(self.arg.step)))
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return lr
        else:
            raise ValueError()

    def print_time(self):
        localtime = time.asctime(time.localtime(time.time()))
        self.print_log("Local current time :  " + localtime)

    def print_log(self, str, print_time=True):
        if print_time:
            localtime = time.asctime(time.localtime(time.time()))
            str = "[ " + localtime + ' ] ' + str
        print(str)
        if self.arg.print_log:
            with open('{}/log.txt'.format(self.arg.work_dir), 'a') as f:
                print(str, file=f)

    def record_time(self):
        self.cur_time = time.time()
        return self.cur_time

    def split_time(self):
        split_time = time.time() - self.cur_time
        self.record_time()
        return split_time

    def _teacher_mm_logits(self, jt, bt, mm, m):
        """Multimodal soft label y_mm (Eq. 25): weighted sum of four CTR-GCN logits."""
        a = self.arg
        return (a.alpha_joint * jt + a.alpha_bone * bt
                + a.alpha_joint_motion * mm + a.alpha_bone_motion * m)

    def extract(self, epoch, prefix='ntu120'):
        self.model.train()
        self.x=0
        self.y=0
        # if self.features_by_layer is None:
        #     self.print_log('{} is not exisit, extract feature first'.format(self.feature_dir))
        #     self.features_by_layer = {} 
        #     self.x = 1
        if self.logit_labels is None:
            self.print_log('{} is not exisit, extract soft labels first'.format(self.soft_label_dir))
            self.logit_labels = {}
            self.y = 0
        loader = self.data_loader['train']
        process = tqdm(loader, ncols=40)

        with torch.no_grad():
            for batch_idx, ((data_bone_true_vel_true, data_bone_false_vel_false, data_bone_false_vel_true, data_bone_true_vel_false), label, index) in enumerate(process):
                data_bone_true_vel_true = data_bone_true_vel_true.float().cuda(self.output_device)
                data_bone_false_vel_false = data_bone_false_vel_false.float().cuda(self.output_device)
                data_bone_false_vel_true = data_bone_false_vel_true.float().cuda(self.output_device)
                data_bone_true_vel_false = data_bone_true_vel_false.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
                teacher_output = []
                jt_output,jt_fea = self.joint_model(data_bone_false_vel_false)
                bt_output,bt_fea = self.bone_model(data_bone_true_vel_false)
                mm_output,mm_fea = self.multi_model(data_bone_true_vel_true)
                m_output,mm_fea = self.motion_model(data_bone_false_vel_true)
                teacher_output = self._teacher_mm_logits(jt_output, bt_output, mm_output, m_output)
                if self.x==1 and self.y==1:
                    for i, ind in enumerate(index):
                        ind = int(ind.cpu().numpy())
                        if ind not in self.logit_labels.keys():
                            self.logit_labels[ind] = teacher_output[i].clone().detach().cpu()
                            # self.features_by_layer[ind] = {
                            #     'jt_fea': jt_fea[i].clone().detach().cpu(),
                            #     'bt_fea': bt_fea[i].clone().detach().cpu(),
                            #     'mm_fea': mm_fea [i].clone().detach().cpu(),
                            #     'm_fea': mm_fea[i].clone().detach().cpu()
                            # }
                            self.features_by_layer[ind] =jt_fea[i].clone().detach().cpu()

                if self.x!=1 and self.y == 1:
                    for i, ind in enumerate(index):
                        ind = int(ind.cpu().numpy())
                        if ind not in self.logit_labels.keys():
                            self.logit_labels[ind] = teacher_output[i].clone().detach().cpu()
                
                if self.y!=1 and self.x==1:
                    for i, ind in enumerate(index):
                        ind = int(ind.cpu().numpy())
                        if ind not in self.features_by_layer.keys():
                            # self.features_by_layer[ind] = {
                            #     'jt_fea': jt_fea[i].clone().detach().cpu(),
                            #     'bt_fea': bt_fea[i].clone().detach().cpu(),
                            #     'mm_fea': mm_fea [i].clone().detach().cpu(),
                            #     'm_fea': mm_fea[i].clone().detach().cpu()
                            # }
                            self.features_by_layer[ind] =jt_fea[i].clone().detach().cpu()

        if  self.logit_labels is not None and self.y==1:
            self.print_log('save extracted soft labels to >>> {}'.format(self.soft_label_dir))
            if not os.path.exists(self.soft_label_dir):
                os.makedirs(self.soft_label_dir)
            soft_label_file = os.path.join(self.soft_label_dir, "soft_labels.pth")
            torch.save(self.logit_labels, soft_label_file)

    def train(self, epoch, save_model=False):
        self.model.train()
        self.print_log('Training epoch: {}'.format(epoch + 1))
        loader = self.data_loader['train']
        self.adjust_learning_rate(epoch)
        train_loss = 0
        train_acc = 0
        train_samples = 0
        loss_value = []
        acc_value = []
        self.train_writer.add_scalar('epoch', epoch, self.global_step)
        self.record_time()
        timer = dict(dataloader=0.001, model=0.001, statistics=0.001)
        process = tqdm(loader, ncols=40)

        for batch_idx, ((data_bone_true_vel_true, data_bone_false_vel_false, data_bone_false_vel_true, data_bone_true_vel_false), label, index) in enumerate(process):
            self.global_step += 1
            with torch.no_grad():
                # Process data
                data_bone_true_vel_true = data_bone_true_vel_true.float().cuda(self.output_device)
                data_bone_false_vel_false = data_bone_false_vel_false.float().cuda(self.output_device)
                data_bone_false_vel_true = data_bone_false_vel_true.float().cuda(self.output_device)
                data_bone_true_vel_false = data_bone_true_vel_false.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
                label_one_hot = F.one_hot(label, 60).float()
                
                teacher_output = []

            # Assemble the data for the model
            data = (data_bone_true_vel_true, data_bone_false_vel_false, 
                    data_bone_false_vel_true, data_bone_true_vel_false)
            timer['dataloader'] += self.split_time()

            # Collect soft-labels from the logit labels
            for i, ind in enumerate(index):
                ind = int(ind.cpu().numpy())
                if ind in self.logit_labels.keys():
                    new_shape = self.logit_labels[ind].reshape(1, -1).shape[1:]
                    if not teacher_output or new_shape == teacher_output[-1].shape[1:]:
                        teacher_output.append(self.logit_labels[ind].reshape(1, -1))
                    else:
                        raise ValueError(f"Shape mismatch for index {ind} in existing logit_labels: expected {teacher_output[-1].shape[1:]}, but got {new_shape}")
                
                if ind not in self.logit_labels.keys():
                    # Generate the soft-labels for the current index (teacher frozen)
                    with torch.no_grad():
                        jt_output, _ = self.joint_model(data_bone_false_vel_false[i][None])
                        bt_output, _ = self.bone_model(data_bone_true_vel_false[i][None])
                        mm_output, _ = self.multi_model(data_bone_true_vel_true[i][None])
                        m_output, _ = self.motion_model(data_bone_false_vel_true[i][None])
                        extract_output = self._teacher_mm_logits(jt_output, bt_output, mm_output, m_output)
                    self.logit_labels[ind] = extract_output.clone().detach().cpu()
                    teacher_output.append(self.logit_labels[ind].reshape(1, -1))

            # Concatenate teacher outputs to form the final teacher soft-labels
            teacher_output = torch.cat(teacher_output, dim=0)
            teacher_output = teacher_output.float().cuda(self.output_device)

            # Forward pass — student SGN returns (logits, kv_list) or logits
            out = self.model(data)
            if isinstance(out, (tuple, list)):
                output = out[0]
            else:
                output = out
            loss_task = self.loss(output, label)
            loss_sdk = self.distill_loss(output, teacher_output)
            loss = self.arg.gamma1 * loss_task + self.arg.gamma2 * loss_sdk

            # Backward pass
            loss.backward()
            self.ex_optimizer.step()
            self.optimizer.step()
            self.ex_optimizer.zero_grad()
            self.optimizer.zero_grad()
            functional.reset_net(self.model)
            
            loss_value.append(loss.data.item())
            timer['model'] += self.split_time()
            
            value, predict_label = torch.max(output.data, 1)
            acc = torch.mean((predict_label == label.data).float())
            acc_value.append(acc.data.item())
            
            self.train_writer.add_scalar('acc', acc, self.global_step)
            self.train_writer.add_scalar('loss', loss.data.item(), self.global_step)
            self.train_writer.add_scalar('loss_task', loss_task.data.item(), self.global_step)
            self.train_writer.add_scalar('loss_sdk', loss_sdk.data.item(), self.global_step)

            # Statistics
            self.lr = self.optimizer.param_groups[0]['lr']
            self.train_writer.add_scalar('lr', self.lr, self.global_step)
            timer['statistics'] += self.split_time()

        # Print training statistics
        proportion = {
            k: '{:02d}%'.format(int(round(v * 100 / sum(timer.values()))))
            for k, v in timer.items()
        }
        self.print_log(
            '\tMean training loss: {:.4f}.  Mean training acc: {:.2f}%.'.format(np.mean(loss_value), np.mean(acc_value) * 100))
        self.print_log('\tTime consumption: [Data]{dataloader}, [Network]{model}'.format(**proportion))

        # Save the model if required
        if save_model:
            state_dict = self.model.state_dict()
            weights = OrderedDict([[k.split('module.')[-1], v.cpu()] for k, v in state_dict.items()])
            torch.save(weights, self.arg.model_saved_name + '-' + str(epoch + 1) + '-' + str(int(self.global_step)) + '.pt')

    def eval(self, epoch, save_score=False, loader_name=['test'], wrong_file=None, result_file=None):
        if wrong_file is not None:
            f_w = open(wrong_file, 'w')
        if result_file is not None:
            f_r = open(result_file, 'w')
        # self.monitor = monitor.Monitor(self.model,device='cuda:2',backend='torch')
        self.model.eval()
        self.print_log('Eval epoch: {}'.format(epoch + 1))
        for ln in loader_name:
            loss_value = []
            test_loss = 0
            test_acc = 0
            test_samples = 0
            score_frag = []
            label_list = []
            pred_list = []
            acc_value = []
            step = 0
            # self.monitor.enable()
            process = tqdm(self.data_loader[ln], ncols=40)
            for batch_idx, ((data_bone_true_vel_true, data_bone_false_vel_false, data_bone_false_vel_true, data_bone_true_vel_false), label, index) in enumerate(process):
                self.global_step += 1
                label_list.append(label)
                with torch.no_grad():
                    data_bone_true_vel_true = data_bone_true_vel_true.float().cuda(self.output_device)
                    data_bone_false_vel_false = data_bone_false_vel_false.float().cuda(self.output_device)
                    data_bone_false_vel_true = data_bone_false_vel_true.float().cuda(self.output_device)
                    data_bone_true_vel_false = data_bone_true_vel_false.float().cuda(self.output_device)
                    label = label.long().cuda(self.output_device)
                    label_one_hot = F.one_hot(label, 60).float()
                    data = (data_bone_true_vel_true, data_bone_false_vel_false, 
                          data_bone_false_vel_true, data_bone_true_vel_false)
                    out = self.model(data)
                    output = out[0] if isinstance(out, (tuple, list)) else out
                    loss = F.cross_entropy(output, label)
                    score_frag.append(output.data.cpu().numpy())
                    loss_value.append(loss.data.item())

                    _, predict_label = torch.max(output.data, 1)
                    pred_list.append(predict_label.data.cpu().numpy())
                    step += 1
                    functional.reset_net(self.model)

                if wrong_file is not None or result_file is not None:
                    predict = list(predict_label.cpu().numpy())
                    true = list(label.data.cpu().numpy())
                    for i, x in enumerate(predict):
                        if result_file is not None:
                            f_r.write(str(x) + ',' + str(true[i]) + '\n')
                        if x != true[i] and wrong_file is not None:
                            f_w.write(str(index[i]) + ',' + str(x) + ',' + str(true[i]) + '\n')
            score = np.concatenate(score_frag)
            loss = np.mean(loss_value)
            if 'ucla' in self.arg.feeder:
                self.data_loader[ln].dataset.sample_name = np.arange(len(score))
            accuracy = self.data_loader[ln].dataset.top_k(score, 1)
            if accuracy > self.best_acc:
                self.best_acc = accuracy
                self.best_acc_epoch = epoch + 1

            print('Accuracy: ', accuracy, ' model: ', self.arg.model_saved_name)
            if self.arg.phase == 'train':
                self.val_writer.add_scalar('loss', loss, self.global_step)
                self.val_writer.add_scalar('acc', accuracy, self.global_step)

            score_dict = dict(
                zip(self.data_loader[ln].dataset.sample_name, score))
            self.print_log('\tMean {} loss of {} batches: {}.'.format(
                ln, len(self.data_loader[ln]), np.mean(loss_value)))
            for k in self.arg.show_topk:
                self.print_log('\tTop{}: {:.2f}%'.format(
                    k, 100 * self.data_loader[ln].dataset.top_k(score, k)))

            if save_score:
                with open('{}/epoch{}_{}_score.pkl'.format(
                        self.arg.work_dir, epoch + 1, ln), 'wb') as f:
                    pickle.dump(score_dict, f)

            # acc for each class:
            label_list = np.concatenate(label_list)
            pred_list = np.concatenate(pred_list)
            confusion = confusion_matrix(label_list, pred_list)
            list_diag = np.diag(confusion)
            list_raw_sum = np.sum(confusion, axis=1)
            each_acc = list_diag / list_raw_sum
            with open('{}/epoch{}_{}_each_class_acc.csv'.format(self.arg.work_dir, epoch + 1, ln), 'w') as f:
                writer = csv.writer(f)
                writer.writerow(each_acc)
                writer.writerows(confusion)

    def start(self):
        self.ma_ets = {(i, j): 1. for i in range(4) for j in range(i+1, 4)}
        if self.arg.phase == 'train':
            self.print_log('Parameters:\n{}\n'.format(str(vars(self.arg))))
            self.global_step = self.arg.start_epoch * len(self.data_loader['train']) / self.arg.batch_size
            def count_parameters(model):
                return sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.print_log(f'# Parameters: {count_parameters(self.model)}')
            for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
                save_model = (((epoch + 1) % self.arg.save_interval == 0) or (
                        epoch + 1 == self.arg.num_epoch)) and (epoch+1) > self.arg.save_epoch
                if self.logit_labels is None:
                    self.extract(epoch)
                self.train(epoch, save_model=save_model)

                self.eval(epoch, save_score=self.arg.save_score, loader_name=['test'])

            # test the best model
            weights_path = glob.glob(os.path.join(self.arg.work_dir, 'runs-'+str(self.best_acc_epoch)+'*'))[0]
            weights = torch.load(weights_path)
            if type(self.arg.device) is list:
                if len(self.arg.device) > 1:
                    weights = OrderedDict([['module.'+k, v.cuda(self.output_device)] for k, v in weights.items()])
            self.model.load_state_dict(weights)

            wf = weights_path.replace('.pt', '_wrong.txt')
            rf = weights_path.replace('.pt', '_right.txt')
            self.arg.print_log = False
            self.eval(epoch=0, save_score=True, loader_name=['test'], wrong_file=wf, result_file=rf)
            self.arg.print_log = True


            num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.print_log(f'Best accuracy: {self.best_acc}')
            self.print_log(f'Epoch number: {self.best_acc_epoch}')
            self.print_log(f'Model name: {self.arg.work_dir}')
            self.print_log(f'Model total number of params: {num_params}')
            self.print_log(f'Weight decay: {self.arg.weight_decay}')
            self.print_log(f'Base LR: {self.arg.base_lr}')
            self.print_log(f'Batch Size: {self.arg.batch_size}')
            self.print_log(f'Test Batch Size: {self.arg.test_batch_size}')
            self.print_log(f'seed: {self.arg.seed}')

        elif self.arg.phase == 'test':
            wf = self.arg.weights.replace('.pt', '_wrong.txt')
            rf = self.arg.weights.replace('.pt', '_right.txt')

            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')
            self.arg.print_log = False
            self.print_log('Model:   {}.'.format(self.arg.model))
            self.print_log('Weights: {}.'.format(self.arg.weights))
            self.eval(epoch=0, save_score=self.arg.save_score, loader_name=['test'], wrong_file=wf, result_file=rf)
            self.print_log('Done.\n')

if __name__ == '__main__':
    parser = get_parser()

    # load arg form config file
    p = parser.parse_args()
    if p.config is not None:
        with open(p.config, 'r') as f:
            default_arg = yaml.safe_load(f)
        key = vars(p).keys()
        for k in default_arg.keys():
            if k not in key:
                print('WRONG ARG: {}'.format(k))
                assert (k in key)
        parser.set_defaults(**default_arg)

    arg = parser.parse_args()
    init_seed(arg.seed)
    processor = Processor(arg)
    processor.start()
