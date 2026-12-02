
from data.bodata import BoData, Sample
from sampler.bo import BOSampler
from mcts.tree import MCTS
from utils.plot import plot_resultses
import torch
import time
import json
import argparse 
import os, random
from loguru import logger
from tqdm import tqdm
import numpy as np
import sys


os.environ["USE_WEIGHT_RANDOM_SAMPLE"] = "YES"  # BO丢弃伪数据时的策略采用反向权重采样 详见BOSampler pseudo_label_sample
RUN_DH = False  # use data harder or not
USE_DIVERSE = False  # use diverse sample before BO or not

BASE_DIR = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/Data"  # dir for data storage
DEFAULT_RANDOM_SEEDS = tuple(range(100, 2100, 100))

# dataset info and hyperparameters
DATASET_HP_MAP = {
    'Suzuki': {
        'num_init_sample': 29,  # num of known data points for BO initialization and regression model training
        'batch_size': 1,  # num of candidates selected in each BO round
        'num_diverse_sample': 0,  # num of candidates selected in diverse sampling before BO
        'category': ['Electrophile','Nucleophile','Ligand','Base','Solvent'],
        'objective': ['Yield'],
        'preprocess': 'default',  # dual target preprocess method
        'preprocess_kwargs': {},
    #    'kappa': 0.01,  # 用于计算节点UCB打分的kappa值（可选）,最强优先级
    },
    'buchwald_Cc1ccc(Nc2ccc(C(F)(F)F)cc2)cc1': {
        'num_init_sample': 7,  # num of known data points for BO initialization and regression model training
        'batch_size': 1,  # num of candidates selected in each BO round
        'num_diverse_sample': 0,  # num of candidates selected in diverse sampling before BO
        'category': ['Reactant2','Ligand','Additive','Base'],
        'objective': ['Yield'],
        'preprocess': 'default',  # dual target preprocess method
        'preprocess_kwargs': {},
        # 'kappa': 0.01,  # 用于计算节点UCB打分的kappa值（可选），最强优先级
    },
    'buchwald_Cc1ccc(Nc2ccccn2)cc1': {
        'num_init_sample': 7,  # num of known data points for BO initialization and regression model training
        'batch_size': 1,  # num of candidates selected in each BO round
        'num_diverse_sample': 0,  # num of candidates selected in diverse sampling before BO
        'category': ['Reactant2','Ligand','Additive','Base'],
        'objective': ['Yield'],
        'preprocess': 'default',  # dual target preprocess method
        'preprocess_kwargs': {},
        # 'kappa': 0.01,  # 用于计算节点UCB打分的kappa值（可选），最强优先级
    },
    'buchwald_Cc1ccc(Nc2cccnc2)cc1': {
        'num_init_sample': 7,  # num of known data points for BO initialization and regression model training
        'batch_size': 1,  # num of candidates selected in each BO round
        'num_diverse_sample': 0,  # num of candidates selected in diverse sampling before BO
        'category': ['Reactant2','Ligand','Additive','Base'],
        'objective': ['Yield'],
        'preprocess': 'default',  # dual target preprocess method
        'preprocess_kwargs': {},
        # 'kappa': 0.01,  # 用于计算节点UCB打分的kappa值（可选），最强优先级
    },
    'buchwald_CCc1ccc(Nc2ccc(C)cc2)cc1': {
        'num_init_sample': 7,  # num of known data points for BO initialization and regression model training
        'batch_size': 1,  # num of candidates selected in each BO round
        'num_diverse_sample': 0,  # num of candidates selected in diverse sampling before BO
        'category': ['Reactant2','Ligand','Additive','Base'],
        'objective': ['Yield'],
        'preprocess': 'default',  # dual target preprocess method
        'preprocess_kwargs': {},
        # 'kappa': 0.01,  # 用于计算节点UCB打分的kappa值（可选），最强优先级
    },
    'buchwald_COc1ccc(Nc2ccc(C)cc2)cc1': {
        'num_init_sample': 7,  # num of known data points for BO initialization and regression model training
        'batch_size': 1,  # num of candidates selected in each BO round
        'num_diverse_sample': 0,  # num of candidates selected in diverse sampling before BO
        'category': ['Reactant2','Ligand','Additive','Base'],
        'objective': ['Yield'],
        'preprocess': 'default',  # dual target preprocess method
        'preprocess_kwargs': {},
        # 'kappa': 0.01,  # 用于计算节点UCB打分的kappa值（可选），最强优先级
    },
    # 'EDBO': {'num_init_sample': 18,  # num of known data points for BO initialization and regression model training
    #            'batch_size': 2,  # num of candidates selected in each BO round
    #            'num_diverse_sample': 6,  # num of candidates selected in diverse sampling before BO
    #            'category': ['Ligand','Base','Solvent','Concentration','Temperature'],
    #            'objective': ['Yield', 'Cost'],  # multi-objective optimization
    #            'preprocess': 'num_logic',  # dual target preprocess method
    #            'preprocess_kwargs': {"p": 1.0, "q": 1.0, "a": -60, "b": 0.1},
    #            'kappa': 1.0,  # 用于计算节点UCB打分的kappa值（可选）
    #            'observed_idx_file': 'split_idx_b30_50.pt',  # 预先划分好的观测数据索引文件（可选）
    #         },
    # 'arylation': [34, 3, 9],
    # 'buchwald_sub1': [7, 1, 3],
    # 'buchwald_sub2': [7, 1, 3],
    }

ORDER_MAP = {
    "Suzuki": {
        "expert": 'order_expert.json',
        'rdkit_auto_clusters': 'order_expert.json',
        'random_auto_clusters_1': 'order_random.json',
        'random_auto_clusters_2': 'order_random.json',
        'random_auto_clusters_3': 'order_random.json',
        'random_auto_clusters_4': 'order_random.json',
        'random_auto_clusters_5': 'order_random.json',
        'llm_consensus_1': "20260508_openai_api_reaction_category_cluster_consensus_llm_run15_temperature0_repeat1/order_consensus.json",
        'llm_consensus_2': "20260508_openai_api_reaction_category_cluster_consensus_llm_run15_temperature0_repeat2/order_consensus.json",
        'llm_consensus_3': "20260508_openai_api_reaction_category_cluster_consensus_llm_run15_temperature0_repeat3/order_consensus.json",
        'llm_consensus_4': "20260508_openai_api_reaction_category_cluster_consensus_llm_run15_temperature0_repeat4/order_consensus.json",
        'llm_consensus_5': "20260508_openai_api_reaction_category_cluster_consensus_llm_run15_temperature0_repeat5/order_consensus.json",
        'single_fixed_llm_1': "20260507_openai_api_reaction_category_cluster_single_llm_run5/order_single_LLM_run1.json",
        'single_fixed_llm_2': "20260507_openai_api_reaction_category_cluster_single_llm_run5/order_single_LLM_run2.json",
        'single_fixed_llm_3': "20260507_openai_api_reaction_category_cluster_single_llm_run5/order_single_LLM_run3.json",
        'single_fixed_llm_4': "20260507_openai_api_reaction_category_cluster_single_llm_run5/order_single_LLM_run4.json",
        'single_fixed_llm_5': "20260507_openai_api_reaction_category_cluster_single_llm_run5/order_single_LLM_run5.json",
    },
    "buchwald_Cc1ccc(Nc2ccc(C(F)(F)F)cc2)cc1": {
        'expert': 'order_expert.json',
    },
    "buchwald_Cc1ccc(Nc2ccccn2)cc1": {
        'expert': 'order_expert.json',
    },
    "buchwald_Cc1ccc(Nc2cccnc2)cc1": {
        'expert': 'order_expert.json',
    },
    "buchwald_CCc1ccc(Nc2ccc(C)cc2)cc1": {
        'expert': 'order_expert.json',
        'rdkit_auto_clusters': 'order_expert.json',
        "random_fixed3_clusters": 'order_random.json',
        'random_auto_clusters_1': 'order_random.json',
        'random_auto_clusters_2': 'order_random.json',
        'random_auto_clusters_3': 'order_random.json',
        'random_auto_clusters_4': 'order_random.json',
        'random_auto_clusters_5': 'order_random.json',
        'single_varied_llm_6': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/order_single_varied_llm_run6.json',
        'single_varied_llm_7': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/order_single_varied_llm_run7.json',
        'single_varied_llm_8': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/order_single_varied_llm_run8.json',
        'single_varied_llm_9': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/order_single_varied_llm_run9.json',
        'single_varied_llm_10': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/order_single_varied_llm_run10.json',
        'llm_consensus_1_mim3_clusters': "20260515_openai_api_reaction_category_cluster_consensus_llm_run15_gpt-5.4_repeat1/order_consensus.json",
        'llm_consensus_2_mim3_clusters': "20260515_openai_api_reaction_category_cluster_consensus_llm_run15_gpt-5.4_repeat2/order_consensus.json",
        'llm_consensus_3_mim3_clusters': "20260515_openai_api_reaction_category_cluster_consensus_llm_run15_gpt-5.4_repeat3/order_consensus.json",
        'llm_consensus_4_mim3_clusters': "20260515_openai_api_reaction_category_cluster_consensus_llm_run15_gpt-5.4_repeat4/order_consensus.json",
        'llm_consensus_5_mim3_clusters': "20260515_openai_api_reaction_category_cluster_consensus_llm_run15_gpt-5.4_repeat5/order_consensus.json",
    },
    "buchwald_COc1ccc(Nc2ccc(C)cc2)cc1": {
        'expert': 'order_expert.json',
    },
}

PARTITION_METHOD_MAP = {
    "Suzuki": {
        # 'wo-tree': 'partition_k-d.json',  # TODO: set keyword: build_tree = False
        'expert': 'partition_expert.json',
        'rdkit_auto_clusters': '20260519_baseline_partitions/partition_rdkit_fingerprint_auto_clusters.json',
        "random_fixed3_clusters": '20260519_baseline_partitions/partition_random_fixed3_clusters_seed20260325.json',
        'random_auto_clusters_1': 'partition_random_auto_clusters_run001.json',
        'random_auto_clusters_2': 'partition_random_auto_clusters_run002.json',
        'random_auto_clusters_3': 'partition_random_auto_clusters_run003.json',
        'random_auto_clusters_4': 'partition_random_auto_clusters_run004.json',
        'random_auto_clusters_5': 'partition_random_auto_clusters_run005.json',
        'llm_consensus_1': 'partition_15_LLM_consensus_temperature0_IUPAC_run1.json',
        'llm_consensus_2': 'partition_15_LLM_consensus_temperature0_IUPAC_run2.json',
        'llm_consensus_3': 'partition_15_LLM_consensus_temperature0_IUPAC_run3.json',
        'llm_consensus_4': 'partition_15_LLM_consensus_temperature0_IUPAC_run4.json',
        'llm_consensus_5': 'partition_15_LLM_consensus_temperature0_IUPAC_run5.json',
        'single_fixed_llm_1': '20260507_openai_api_reaction_category_cluster_single_llm_run5/partition_single_LLM_run1.json',
        'single_fixed_llm_2': '20260507_openai_api_reaction_category_cluster_single_llm_run5/partition_single_LLM_run2.json',
        'single_fixed_llm_3': '20260507_openai_api_reaction_category_cluster_single_llm_run5/partition_single_LLM_run3.json',
        'single_fixed_llm_4': '20260507_openai_api_reaction_category_cluster_single_llm_run5/partition_single_LLM_run4.json',
        'single_fixed_llm_5': '20260507_openai_api_reaction_category_cluster_single_llm_run5/partition_single_LLM_run5.json',
    },
    "buchwald_Cc1ccc(Nc2ccc(C(F)(F)F)cc2)cc1": {
        'expert': 'partition_expert.json',
    },
    "buchwald_Cc1ccc(Nc2ccccn2)cc1": {
        'expert': 'partition_expert.json',
    },
    "buchwald_Cc1ccc(Nc2cccnc2)cc1": {
        'expert': 'partition_expert.json',
    },
    "buchwald_CCc1ccc(Nc2ccc(C)cc2)cc1": {
        'expert': 'partition_expert.json',
        'rdkit_auto_clusters': 'baseline_partitions_auto/partition_rdkit_fingerprint_auto_clusters.json',
        'random_auto_clusters_1': 'baseline_partitions_auto/partition_random_auto_clusters_run001.json',
        'random_auto_clusters_2': 'baseline_partitions_auto/partition_random_auto_clusters_run002.json',
        'random_auto_clusters_3': 'baseline_partitions_auto/partition_random_auto_clusters_run003.json',
        'random_auto_clusters_4': 'baseline_partitions_auto/partition_random_auto_clusters_run004.json',
        'random_auto_clusters_5': 'baseline_partitions_auto/partition_random_auto_clusters_run005.json',
        'llm_consensus_1_mim3_clusters': 'partition_15_LLM_consensus_temperature0_run1_mim3_clusters.json',
        'llm_consensus_2_mim3_clusters': 'partition_15_LLM_consensus_temperature0_run2_mim3_clusters.json',
        'llm_consensus_3_mim3_clusters': 'partition_15_LLM_consensus_temperature0_run3_mim3_clusters.json',
        'llm_consensus_4_mim3_clusters': 'partition_15_LLM_consensus_temperature0_run4_mim3_clusters.json',
        'llm_consensus_5_mim3_clusters': 'partition_15_LLM_consensus_temperature0_run5_mim3_clusters.json',
        'single_varied_llm_6': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/partition_single_varied_llm_run6.json',
        'single_varied_llm_7': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/partition_single_varied_llm_run7.json',
        'single_varied_llm_8': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/partition_single_varied_llm_run8.json',
        'single_varied_llm_9': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/partition_single_varied_llm_run9.json',
        'single_varied_llm_10': '20260526_openai_api_reaction_category_cluster_consensus_single_variled_llm_run15/partition_single_varied_llm_run10.json',
    },
    "buchwald_COc1ccc(Nc2ccc(C)cc2)cc1": {
        'expert': 'partition_expert.json',
    },
}

# PSEUDO_METHOD_MAP = {  # EDBO project
#     'SFT_1.0': 'data_volume_1/LLM_predict.pt',
#     'SFT_2.5': 'data_volume_2.5/LLM_predict.pt',
#     'SFT_5.0': 'data_volume_5/LLM_predict.pt',
#     'SFT_10.0': 'data_volume_10/LLM_predict.pt',
#     'SFT_20.0': 'data_volume_20/LLM_predict.pt',
#     'SFT_40.0': 'data_volume_40/LLM_predict.pt',
#     'SFT_60.0': 'data_volume_60/LLM_predict.pt',
#     # 'random': 'yields_random.pt',
#     }
PSEUDO_METHOD_MAP = {
    "Suzuki": {
        'SFT_0.1': 'SFT_0.1/LLM_predict.pt',
        'SFT_0.25': 'SFT_0.25/LLM_predict.pt',
        'SFT_0.5': 'SFT_0.5/LLM_predict.pt',
        'SFT_1.0': 'SFT_1.0/LLM_predict.pt',
        'SFT_2.0': 'SFT_2.0/LLM_predict.pt',
        'SFT_4.0': 'SFT_4.0/LLM_predict.pt',
        'SFT_8.0': 'SFT_8.0/LLM_predict.pt',
        'SFT_16.0': 'SFT_16.0/LLM_predict.pt',
        'SFT_32.0': 'SFT_32.0/LLM_predict.pt',
    },
    "buchwald_Cc1ccc(Nc2ccc(C(F)(F)F)cc2)cc1": {
        'SFT_0.1': 'SFT_0.1/LLM_predict.pt',
        'SFT_0.25': 'SFT_0.25/LLM_predict.pt',
        'SFT_0.5': 'SFT_0.5/LLM_predict.pt',
        'SFT_1.0': 'SFT_1.0/dry_run_seed_06/LLM_predict.pt',
        'SFT_2.0': 'SFT_2.0/LLM_predict.pt',
        'SFT_4.0': 'SFT_4.0/LLM_predict.pt',
        'SFT_8.0': 'SFT_8.0/LLM_predict.pt',
        'SFT_16.0': 'SFT_16.0/LLM_predict.pt',
    },
    "buchwald_Cc1ccc(Nc2ccccn2)cc1": {
        'SFT_0.1': 'SFT_0.1/LLM_predict.pt',
        'SFT_0.25': 'SFT_0.25/LLM_predict.pt',
        'SFT_0.5': 'SFT_0.5/LLM_predict.pt',
        'SFT_1.0': 'SFT_1.0/dry_run_seed_06/LLM_predict.pt',
        'SFT_2.0': 'SFT_2.0/LLM_predict.pt',
        'SFT_4.0': 'SFT_4.0/LLM_predict.pt',
        'SFT_8.0': 'SFT_8.0/LLM_predict.pt',
        'SFT_16.0': 'SFT_16.0/LLM_predict.pt',
    },
    "buchwald_Cc1ccc(Nc2cccnc2)cc1":{
        'SFT_0.1': 'SFT_0.1/LLM_predict.pt',
        'SFT_0.25': 'SFT_0.25/LLM_predict.pt',
        'SFT_0.5': 'SFT_0.5/LLM_predict.pt',
        'SFT_1.0': 'SFT_1.0/dry_run_seed_06/LLM_predict.pt',
        'SFT_2.0': 'SFT_2.0/LLM_predict.pt',
        'SFT_4.0': 'SFT_4.0/LLM_predict.pt',
        'SFT_8.0': 'SFT_8.0/LLM_predict.pt',
        'SFT_16.0': 'SFT_16.0/LLM_predict.pt',
    },
    "buchwald_CCc1ccc(Nc2ccc(C)cc2)cc1": {
        'SFT_0.1': 'SFT_0.1/LLM_predict.pt',
        'SFT_0.25': 'SFT_0.25/LLM_predict.pt',
        'SFT_0.5': 'SFT_0.5/LLM_predict.pt',
        'SFT_1.0': 'SFT_1.0/dry_run_seed_06/LLM_predict.pt',
        'SFT_2.0': 'SFT_2.0/LLM_predict.pt',
        'SFT_4.0': 'SFT_4.0/LLM_predict.pt',
        'SFT_8.0': 'SFT_8.0/LLM_predict.pt',
        'SFT_16.0': 'SFT_16.0/LLM_predict.pt',
        'SFT_32.0': 'SFT_32.0/LLM_predict.pt',
    },
    "buchwald_COc1ccc(Nc2ccc(C)cc2)cc1": {
        'SFT_0.1': 'SFT_0.1/LLM_predict.pt',
        'SFT_0.25': 'SFT_0.25/LLM_predict.pt',
        'SFT_0.5': 'SFT_0.5/LLM_predict.pt',
        'SFT_1.0': 'SFT_1.0/dry_run_seed_06/LLM_predict.pt',
        'SFT_2.0': 'SFT_2.0/LLM_predict.pt',
        'SFT_4.0': 'SFT_4.0/LLM_predict.pt',
        'SFT_8.0': 'SFT_8.0/LLM_predict.pt',
        'SFT_16.0': 'SFT_16.0/LLM_predict.pt',
        'SFT_32.0': 'SFT_32.0/LLM_predict.pt',
    },
}

logger.remove()
logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def set_parameters(
        dataset_name: str, 
        partition_method: str,
        pseudo_method: str,
        kappa: float = 0.01,
    ):
    '''return all paths and hyperparameters based on dataset name.
    '''
    parameters = {'dataset_name': dataset_name, 'partition_method': partition_method, 'kappa': kappa}
    # dataset info and hyperparameters
    parameters.update(DATASET_HP_MAP[dataset_name])
    parameters['build_tree'] = False if partition_method == 'wo-tree' else True
    # paths
    parameters['search_space'] = f"{BASE_DIR}/00-basic/{dataset_name}/searchspace_name.csv"
    if 'observed_idx_file' in parameters:
        parameters['observed_idx'] = torch.load(f"{BASE_DIR}/00-basic/{dataset_name}/{parameters['observed_idx_file']}")['train']
    else:
        parameters['observed_idx'] = torch.load(f"{BASE_DIR}/00-basic/{dataset_name}/train_test_split_idx.pt")['train']
    parameters['order'] = json.load(open(f"{BASE_DIR}/01-cluster/{dataset_name}/{ORDER_MAP[dataset_name][partition_method]}"))
    parameters['cluster'] = json.load(open(f"{BASE_DIR}/01-cluster/{dataset_name}/{PARTITION_METHOD_MAP[dataset_name][partition_method]}"))
    parameters['pseudo_data'] = f"{BASE_DIR}/02-regression/{dataset_name}/{PSEUDO_METHOD_MAP[dataset_name][pseudo_method]}"
    parameters['handled_idx'] = f"{BASE_DIR}/02-regression/{dataset_name}/handled_idx.npy"  # data harder modification

    pretty_params = "\n".join([f"  - {k}: {parameters[k]}" for k in sorted(parameters.keys())])
    logger.info(f"loaded parameters:\n{pretty_params}")

    return parameters

def return_dataset(parameters: dict):
    ''''return dataset based on dataset name, and do data harder if needed.
    '''
    dataset = BoData.read_dryexp_data(
        parameters['search_space'],
        parameters['objective'],
        parameters['category'],
        parameters['preprocess'],
        parameters['preprocess_kwargs'],
        )
    dataset.load_data_prediction(
        parameters['pseudo_data'],
        parameters['preprocess'],
        parameters['preprocess_kwargs'],
        )
    logger.info(f"loaded dataset, length = {len(dataset)}")
        
    if RUN_DH:
        logger.info("="*50+"Running with DH"+"="*50)
        parameters['observed_idx'] = dataset.make_data_harder_from_npy(
            parameters['handled_idx'], parameters['observed_idx'])
        logger.info(f"dataset length after data harder: {len(dataset)}")

    return dataset

def run_all(
        repeat_time: int,  # default=1
        iteration: int,  # default=40, total rounds of dry experiments
        pseudo_label_drop_strategy: str, # default='weight_random', the strategy for dropping pseudo data, can be 'fixed' or 'weight_random'
        parameters: dict,
    ):
    '''Full ChemBOSS'''
    results = []
    for _ in range(repeat_time):
        result = []
        dataset = return_dataset(parameters)
        # build tree
        mcts = MCTS(
            dataset=dataset,
            sampler=BOSampler(dataset),
            batch_size=parameters['batch_size'],
            variable_nums=len(parameters['order']),
            n_candidates=20,
            num_init_samples=parameters['num_init_sample']
            )
        # use observed value and pseudo data to init tree
        obs = mcts.observed_init_tree(
            parameters['cluster'],
            parameters['order'],
            parameters['observed_idx'],
            pseudo_label=True,
            dont_build_tree=False,
            kappa=parameters['kappa'] if 'kappa' in parameters else 1.0,
            )
        # do diverse sampling
        if USE_DIVERSE:
            obs = mcts.diverse_sample(
                pseudo_label=True,
                is_tree_exist=True,
                num_diverse_sample=parameters['num_diverse_sample'],
                )
            result.extend(obs)
            # BO rounds = iteration-1, because the first round is already used for diverse sampling
            for i in tqdm(range(1, iteration)):
                # use pseudo data and tree to search
                obs = mcts.search(
                    pseudo_label=True, 
                    iteration_index=i, 
                    pseudo_label_drop_strategy=pseudo_label_drop_strategy
                )
                result.extend(obs)
        else:
            # BO rounds = iteration
            for i in tqdm(range(iteration)):
                # use pseudo data and tree to search
                obs = mcts.search(
                    pseudo_label=True, 
                    iteration_index=i,
                    pseudo_label_drop_strategy=pseudo_label_drop_strategy
                )
                result.extend(obs)
        results.append(result)

    return results

def run_wo_pseudo_data(
        repeat_time: int,  # default=1
        iteration: int,  # default=40, total rounds of dry experiments
        pseudo_label_drop_strategy: str, # default='weight_random', the strategy for dropping pseudo data, can be 'fixed' or 'weight_random'
        parameters: dict,
    ):
    '''w/o data module'''
    results = []
    for _ in range(repeat_time):
        result = []
        dataset = return_dataset(parameters)
        # build tree
        mcts = MCTS(
            dataset=dataset,
            sampler=BOSampler(dataset),
            batch_size=parameters['batch_size'],
            variable_nums=len(parameters['order']),
            n_candidates=20,
            num_init_samples=parameters['num_init_sample']
            )
        # use observed value to init tree
        obs = mcts.observed_init_tree(
            parameters['cluster'],
            parameters['order'],
            parameters['observed_idx'],
            pseudo_label=False,
            dont_build_tree=False,
            kappa=parameters['kappa'] if 'kappa' in parameters else 1.0,
            )
        # do diverse sampling
        if USE_DIVERSE:
            obs = mcts.diverse_sample(
                pseudo_label=False,
                is_tree_exist=True,
                num_diverse_sample=parameters['num_diverse_sample'],
                )
            result.extend(obs)
            # BO rounds = iteration-1, because the first round is already used for diverse sampling
            for i in tqdm(range(1, iteration)):
                # no pseudo data and tree to search
                obs = mcts.search(pseudo_label=False, iteration_index=i)
                result.extend(obs)
        else:
            # BO rounds = iteration
            for i in tqdm(range(iteration)):
                # no pseudo data and tree to search
                obs = mcts.search(pseudo_label=False, iteration_index=i)
                result.extend(obs)
        results.append(result)

    return results

def run_wo_tree(
        repeat_time: int,  # default=1
        iteration: int,  # default=40, total rounds of dry experiments
        pseudo_label_drop_strategy: str, # default='weight_random', the strategy for dropping pseudo data, can be 'fixed' or 'weight_random'
        parameters: dict,
    ):
    '''w/o knowledge module'''
    results = []
    for _ in range(repeat_time):
        result = []
        dataset = return_dataset(parameters)
        # build tree
        mcts = MCTS(
            dataset=dataset,
            sampler=BOSampler(dataset),
            batch_size=parameters['batch_size'],
            variable_nums=len(parameters['order']),
            n_candidates=20,
            # use_diverse_sample=DIVERSE,
            num_init_samples=parameters['num_init_sample']
            )
        # use observed value and pseudo data to init tree, do not build tree
        obs = mcts.observed_init_tree(
            parameters['cluster'],
            parameters['order'],
            parameters['observed_idx'],
            pseudo_label=True,
            dont_build_tree=True,
            )
        # do diverse sampling
        if USE_DIVERSE:
            obs = mcts.diverse_sample(
                pseudo_label=True,
                is_tree_exist=False,
                num_diverse_sample=parameters['num_diverse_sample'],
                )
            result.extend(obs)
            # BO rounds = iteration-1, because the first round is already used for diverse sampling
            for i in tqdm(range(1,iteration)):
                # use pseudo data and no tree to search
                obs = mcts.baseline_search(
                    pseudo_label=True, 
                    pseudo_label_drop_strategy=pseudo_label_drop_strategy
                )
                result.extend(obs)
        else:
            # BO rounds = iteration
            for i in tqdm(range(iteration)):
                # use pseudo data and no tree to search
                obs = mcts.baseline_search(
                    pseudo_label=True, 
                    pseudo_label_drop_strategy=pseudo_label_drop_strategy
                )
                result.extend(obs)
        results.append(result)

    return results

def run_wo_both(
        repeat_time: int,  # default=1
        iteration: int,  # default=40, total rounds of dry experiments
        pseudo_label_drop_strategy: str, # default='weight_random', the strategy for dropping pseudo data, can be 'fixed' or 'weight_random'
        parameters: dict,
    ):
    '''w/o both module'''
    results = []
    for _ in range(repeat_time):
        result = []
        dataset = return_dataset(parameters)
        # build tree
        mcts = MCTS(
            dataset=dataset,
            sampler=BOSampler(dataset),
            batch_size=parameters['batch_size'],
            variable_nums=len(parameters['order']),
            n_candidates=20,
            # use_diverse_sample=DIVERSE,
            num_init_samples=parameters['num_init_sample']
            )
        # use observed value to init tree, do not build tree
        obs = mcts.observed_init_tree(
            parameters['cluster'],
            parameters['order'],
            parameters['observed_idx'],
            pseudo_label=False,
            dont_build_tree=True,
            )
        # do diverse sampling
        if USE_DIVERSE:
            obs = mcts.diverse_sample(
                pseudo_label=False,
                is_tree_exist=False,
                num_diverse_sample=parameters['num_diverse_sample'],
                )
            result.extend(obs)
            # BO rounds = iteration-1, because the first round is already used for diverse sampling
            for i in tqdm(range(1,iteration)):
                # no pseudo data and no tree to search
                obs = mcts.baseline_search(pseudo_label=False)
                result.extend(obs)
        else:
            # BO rounds = iteration
            for i in tqdm(range(iteration)):
                # no pseudo data and no tree to search
                obs = mcts.baseline_search(pseudo_label=False)
                result.extend(obs)
        results.append(result)

    return results


MODULE_ABLATION_MAP = {
    'full': run_all,
    'wo_data': run_wo_pseudo_data,
    'wo_knowledge': run_wo_tree,
    'wo_both': run_wo_both,
}

def main(args, random_seed, kappa= float):

    # read basic parameters
    repeat_time = args.repeat_time
    iteration = args.iteration
    dataset_name = args.dataset_name
    partition_method = args.partition_method
    pseudo_method = args.pseudo_method
    activated_module = args.activated_module
    job_name = args.job_name
    drop_pseudo_data_strategy = args.drop_pseudo_data_strategy
    setup_seed(random_seed)
    # read parameters based on dataset name used
    parameters = set_parameters(dataset_name, partition_method, pseudo_method, kappa=kappa)
    # make results save path
    if args.output_dir:
        results_path = args.output_dir
    else:
        results_path = f'{BASE_DIR}/03-bo/{dataset_name}/{job_name}/{kappa}/{activated_module}/{partition_method}/{pseudo_method}'
    os.makedirs(results_path, exist_ok=True)

    # start running
    logger.info("="*50+f"Running ChemBOSS"+"="*50)
    resultses = []
    resultses.append(MODULE_ABLATION_MAP[activated_module](repeat_time, iteration, drop_pseudo_data_strategy, parameters))
    # save raw results    
    now_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    pt_path = os.path.join(results_path, rf'seed_{random_seed}_{repeat_time}+{iteration}_raw_results_'+now_time+'.pt')
    torch.save(resultses, pt_path)
    logger.info(f"raw results saved to {pt_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat_time', type=int, default=1)
    parser.add_argument('--iteration', type=int, default=40)
    parser.add_argument('--dataset_name', type=str, choices=sorted(DATASET_HP_MAP), default='Suzuki')
    parser.add_argument(
        '--partition_method',
        type=str,
        choices=sorted({method for methods in PARTITION_METHOD_MAP.values() for method in methods}),
        default='expert',
    )
    parser.add_argument(
        '--pseudo_method',
        type=str,
        choices=sorted({method for methods in PSEUDO_METHOD_MAP.values() for method in methods}),
        default='SFT_1.0',
    )
    parser.add_argument('--activated_module', type=str, choices=sorted(MODULE_ABLATION_MAP), default='full')
    parser.add_argument('--job_name', type=str, default='dryexp_reproduction')
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Exact trajectory output directory. Defaults to Data/03-bo/<dataset>/<job_name>/<kappa>/<module>/<partition>/<pseudo>.',
    )
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=list(DEFAULT_RANDOM_SEEDS),
        help='Random seeds to run. The default is 100, 200, ..., 2000 (20 independent seeds).',
    )
    parser.add_argument(
        '--drop_pseudo_data_strategy', 
        type=str, 
        default='weight_random',
        help='the optional strategies for dropping pseudo data are <fixed> and <weight_random>, ' \
        'where fixed means dropping a fixed portion of pseudo data '
        'and weight_random means dropping pseudo data with a probability proportional to its predicted value.'
        ' (i.e., the higher the predicted value, the less likely it will be dropped).'
    )
    parser.add_argument(
        '--kappa', 
        type=float, 
        nargs="+", 
        default=[0.01], 
        help='例如: --kappa 0.5 1.0 2.0'
    )  # 新增参数
    args = parser.parse_args()

    start_time = time.time()
    if not args.seeds:
        parser.error('--seeds must contain at least one random seed')

    logger.info(f"Running with seeds: {args.seeds}")
    for kappa in args.kappa:
        logger.info(f"Running with kappa = {kappa}")
        for seed in args.seeds:
            main(args, seed, kappa)
    end_time = time.time()
    logger.success(f"total time: {end_time-start_time}")
