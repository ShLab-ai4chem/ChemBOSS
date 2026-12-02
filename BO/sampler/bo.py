from type.sampler import Sampler
from data.bodata import BoData
from typing import List, Dict, Optional
import torch
import numpy as np
from loguru import logger
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.acquisition import (
    qLogExpectedImprovement,
    ExpectedImprovement,
    UpperConfidenceBound,
    qExpectedImprovement,
    qUpperConfidenceBound,
)
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from botorch import fit_gpytorch_mll
from utils.acq import optimize_acqf_discrete_idx, optimize_acqf_discrete_weighted_idx


class BOSampler(Sampler):
    def __init__(self, dataset: BoData, init_x=None, init_y=None):
        super().__init__(dataset, init_x, init_y)
        if init_x is not None:

            self.train_x = init_x
            self.train_y = init_y
            self.init_model(self.train_x, self.train_y)
        else:
            self.train_x = torch.Tensor([])
            self.train_y = torch.Tensor([])

    def update_train(self, idx: List[int], obj: torch.Tensor) -> None:
        feats = torch.vstack([self.dataset[idx].feat for idx in idx])
        self.train_x = torch.cat([self.train_x, feats])
        self.train_y = torch.cat([self.train_y, obj])

    def acq_score(self, sub_space_idx: List[int]) -> torch.Tensor:
        acq = qLogExpectedImprovement(self.model, best_f=self.train_y.max())
        search_space = torch.vstack([self.dataset[idx].feat for idx in sub_space_idx])
        search_space = search_space.view(
            search_space.shape[0], 1, search_space.shape[-1]
        )
        acq_score = acq(search_space)
        return acq_score

    def pseudo_label_sample(
        self, 
        sub_space_idx: List[int], 
        n_sample: int, 
        weight: torch.Tensor = None,
        pseudo_lable_drop_strategy:str = 'fixed',
    ) -> List[int]:
        
        factor = min(0.5, 1 - self.train_y.max() / 100)
        logger.debug(f'drop pseduo factor: {factor}, drop strategy: {pseudo_lable_drop_strategy}')
        # factor = min(0.3, 1 - self.train_y.max() / 100)
        # if self.train_y.max() < 50:
        #     factor = 0
        
        predict_value = torch.vstack(
            [self.dataset[idx].predict_value for idx in sub_space_idx]
        )
        # 完整子空间
        search_space = torch.vstack([self.dataset[idx].feat for idx in sub_space_idx])
        #####################################

        if pseudo_lable_drop_strategy == 'fixed':
            pseudo_point = zip(search_space, predict_value)
            
            pseudo_point = sorted(pseudo_point, key=lambda x: x[1],reverse=True)
            # 丢部分伪数据
            pseudo_point = pseudo_point[int(len(pseudo_point) * factor) :]
        elif pseudo_lable_drop_strategy == 'weight_random':
            yields = predict_value.detach().numpy()
            inv_weights = 1.0 / (yields - yields.min() + 1e-6)  # 反向
            inv_weights = inv_weights.flatten()
            inv_weights /= inv_weights.sum()

            keep_size = int(inv_weights.shape[0] * (1 - factor))
            if keep_size <= 0:
                keep_size = 1
            keep_indices = np.random.choice(
                inv_weights.shape[0], size=keep_size, replace=False, p=inv_weights
            )
            # 按原始顺序返回保留的样本
            temp_predict_value = [predict_value[i] for i in sorted(keep_indices)]
            temp_search_space = [search_space[i] for i in sorted(keep_indices)]
            pseudo_point = [ (temp_search_space[idx], v) for idx, v in enumerate(temp_predict_value)]
        
        #random_pseudo_point = torch.randperm(len(pseudo_point))
        pseudo_x = torch.vstack([x[0] for x in pseudo_point])
        pseudo_y = torch.vstack([x[1] for x in pseudo_point])
        # pseudo_x = torch.vstack([pseudo_point[i][0] for i in random_pseudo_point])
        # pseudo_y = torch.vstack([pseudo_point[i][1] for i in random_pseudo_point])
        pseudo_x = torch.concat([pseudo_x, self.train_x])
        pseudo_y = torch.concat([pseudo_y, self.train_y])
        # 用没被丢掉的点初始化bo模型
        self.pseudo_init_model(pseudo_x, pseudo_y, self.model.state_dict())
        acq = qLogExpectedImprovement(self.model, best_f=self.train_y.max())
        # acq = qUpperConfidenceBound()     # tofix
        #####################################
        if weight is not None:
            # 完整子空间都有可能推荐
            candidates = optimize_acqf_discrete_weighted_idx(
                acq, q=n_sample, choices=search_space, weights=weight
            ).tolist()
        else:
            candidates = optimize_acqf_discrete_idx(
                acq, q=n_sample, choices=search_space
            ).tolist()
        candidates = (
            [sub_space_idx[idx] for idx in candidates]
            if isinstance(candidates, list)
            else [sub_space_idx[candidates]]
        )
        feats = torch.vstack([self.dataset[idx].feat for idx in candidates])
        self.train_x = torch.cat([self.train_x, feats])
        obj = torch.vstack([self.dataset[idx]._observed_value for idx in candidates])
        self.train_y = torch.cat([self.train_y, obj])
        self.init_model(self.train_x, self.train_y, self.model.state_dict())
        return candidates
    
    
    def real_exp_pseudo_label_sample(
        self,
        sub_space_idx: List[int],
        n_sample: int,
        cur_time:int,
        weight: torch.Tensor = None,
        eta = 0.001,
        beta = 0.01,
        n_times = 20,
        mask:List[int] = None,
        return_acq_values:bool = False
    ) -> List[int]:
        
        # 将子空间中已经被选为真实实验的点（即mask中的点）排除在可探索空间之外，确保BO模型和采集函数只考虑未被选为真实实验的点
        avali_idx = [idx for idx in sub_space_idx if idx not in mask]

        # 计算删除伪数据的比例
        # 随着真实实验的进行逐渐增加，初始阶段保留更多的伪数据以引导模型学习，后续阶段逐渐减少伪数据的影响以更依赖真实数据
        factor = min(0.3, 1 - self.train_y.max() / 100)
        # if self.train_y.max() < 50:
        #     factor = 0

        # 读取伪数据
        predict_value = torch.vstack(
            [self.dataset[idx].predict_value for idx in avali_idx]
        )
        print(f'predict_value shape {predict_value.shape}')
        
        # 设定可探索空间（排除mask数据点）
        print(f'sub_space_idx length: {len(sub_space_idx)}')
        print(f'avali_idx length: {len(avali_idx)}')
        search_space = torch.vstack(
            [self.dataset[idx].feat for idx in avali_idx]
        )
        print(f'search_space shape {search_space.shape}')

        # 对伪数据进行丢弃
        pseudo_point = zip(search_space, predict_value)
        pseudo_point = sorted(pseudo_point, key=lambda x: x[1], reverse=True)  # 按照预测值排序
        print(f'pseudo_point length: {len(pseudo_point)}')
        pseudo_point = pseudo_point[int(len(pseudo_point) * factor) :]  # 保留预测值较高的部分
        print(f'pseudo_point length after dump: {len(pseudo_point)}')
        random_pseudo_point = torch.randperm(len(pseudo_point))
        #  random_pseudo_point = torch.randperm(factor * len(search_space))
        
        # 将剩余的伪数据与真实数据一起用于初始化BO模型，指导候选点的选择
        # pseudo_x = torch.vstack([x[0] for x in pseudo_point])
        # pseudo_y = torch.vstack([x[1] for x in pseudo_point])
        pseudo_x = torch.vstack([pseudo_point[i][0] for i in random_pseudo_point])
        pseudo_y = torch.vstack([pseudo_point[i][1] for i in random_pseudo_point])
        pseudo_x = torch.concat([pseudo_x, self.train_x])
        pseudo_y = torch.concat([pseudo_y, self.train_y])

        self.pseudo_init_model(pseudo_x, pseudo_y, self.model.state_dict())
        if cur_time<(n_times/2):
            acq = qLogExpectedImprovement(self.model, best_f=self.train_y.max(),eta = eta)
        elif cur_time>=(n_times/2):
            acq = qUpperConfidenceBound(self.model, beta=beta)
        
        # 根据更新后的模型和设定的采集函数，选择新的候选点进行真实实验
        if weight is not None:
            candidates = optimize_acqf_discrete_weighted_idx(
                acq, q=n_sample, choices=search_space, weights=weight
            ).tolist()
        else:
            if return_acq_values:
                candidates, acq_val = optimize_acqf_discrete_idx(
                    acq, q=n_sample, choices=search_space, return_acq_values=True
                )
            else:
                candidates = optimize_acqf_discrete_idx(
                    acq, q=n_sample, choices=search_space
                ).tolist()

        # true_candidates = (
        #     [sub_space_idx[idx] for idx in candidates]
        #     if isinstance(candidates, list)
        #     else [sub_space_idx[candidates]]
        # )
        # print(f'sub_space_idx: {sub_space_idx}')
        # print(f'selected candidates in sub_space_idx: {true_candidates}')

        candidates = (
            [avali_idx[idx] for idx in candidates]
            if isinstance(candidates, list)
            else [avali_idx[candidates]]
        )
        print(f'avali_idx: {avali_idx}')
        print(f'selected candidates in avali_idx: {candidates}')

        print(f'mask: {mask}')

        if return_acq_values:
            return candidates, acq_val
        else:
            return candidates

    def real_exp(
        self,
        sub_space_idx: List[int],
        n_sample: int,
        weight: torch.Tensor = None,
        mask:List[int] = None,
    ) -> List[int]:
        
        # 仅使用真实数据训练BO模型，确保采集函数的选择完全基于真实数据的学习结果
        acq = qLogExpectedImprovement(self.model, best_f=self.train_y.max())

        # 将子空间中已经被选为真实实验的点（即mask中的点）排除在可探索空间之外，确保BO模型和采集函数只考虑未被选为真实实验的点
        avali_idx = [idx for idx in sub_space_idx if idx not in mask]
        search_space = torch.vstack(
            [self.dataset[idx].feat for idx in avali_idx]
        )

        # 根据更新后的模型和设定的采集函数，选择新的候选点进行真实实验
        if weight is not None:
            candidates = optimize_acqf_discrete_weighted_idx(
                acq, q=n_sample, choices=search_space, weights=weight
            ).tolist()
        else:
            candidates = optimize_acqf_discrete_idx(
                acq, q=n_sample, choices=search_space
            ).tolist()
        # for i in n_sample:
        #     if i < 10:
        #         acq = qLogExpectedImprovement(self.model, best_f=self.train_y.max(),eta=(i+1)*0.001)
        #     else:
        #         acq = qUpperConfidenceBound(self.model, beta=(i-9)*0.1)

        candidates = (
            [avali_idx[idx] for idx in candidates]
            if isinstance(candidates, list)
            else [avali_idx[candidates]]
        )
        # for idx in candidates:  # 此部分功能在湿实验中使用mask实现
        #     self.dataset[idx]._is_observed = True

        return candidates
    def sample(
        self, sub_space_idx: List[int], n_sample: int, weight: torch.Tensor = None
    ) -> List[int]:
        acq = qLogExpectedImprovement(self.model, best_f=self.train_y.max())
        search_space = torch.vstack([self.dataset[idx].feat for idx in sub_space_idx])
        # print('sub space have {} points'.format(search_space.shape[0]))
        if weight is not None:
            candidates = optimize_acqf_discrete_weighted_idx(
                acq, q=n_sample, choices=search_space, weights=weight
            ).tolist()
        else:
            candidates = optimize_acqf_discrete_idx(
                acq, q=n_sample, choices=search_space
            ).tolist()
        candidates = (
            [sub_space_idx[idx] for idx in candidates]
            if isinstance(candidates, list)
            else [sub_space_idx[candidates]]
        )
        feats = torch.vstack([self.dataset[idx].feat for idx in candidates])
        self.train_x = torch.cat([self.train_x, feats])
        obj = torch.vstack([self.dataset[idx]._observed_value for idx in candidates])
        self.train_y = torch.cat([self.train_y, obj])
        self.init_model(self.train_x, self.train_y, self.model.state_dict())

        return candidates

    def init_model(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        state_dict: Optional[Dict] = None,
    ):
        self.model = SingleTaskGP(
            train_x,
            train_y,
            input_transform=Normalize(d=train_x.shape[-1]),
            outcome_transform=Standardize(m=1),
        ).to(train_x)
        self.mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        if state_dict is not None:
            self.model.load_state_dict(state_dict)
        fit_gpytorch_mll(self.mll)

    def pseudo_init_model(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        state_dict: Optional[Dict] = None,
    ):
        self.model = SingleTaskGP(
            train_x,
            train_y,
            input_transform=Normalize(d=train_x.shape[-1]),
            outcome_transform=Standardize(m=1),
        ).to(train_x)
        self.mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        if state_dict is not None:
            self.model.load_state_dict(state_dict)
            

