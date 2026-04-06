
"""
data_utils.py
=============
Carga, preprocesamiento y DataLoaders para el dataset Mafengwo.
Incluye partición de validación a partir de train con negativos FIJOS.
"""

import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set

import torch
from torch.utils.data import Dataset, DataLoader


# ──────────────────────────────────────────────────────────────
# 1.  CARGA DE ARCHIVOS RAW
# ──────────────────────────────────────────────────────────────

def _load_pairwise(path: str) -> List[Tuple[int, int]]:
    data = []
    with open(path) as f:
        for line in f:
            a, b = map(int, line.strip().split())
            data.append((a, b))
    return data


def _load_negatives(path: str) -> Dict[Tuple[int, int], List[int]]:
    neg = {}
    with open(path) as f:
        for line in f:
            key_str, rest = line.strip().split(' ', 1)
            a, b = map(int, key_str.strip('()').split(','))
            neg[(a, b)] = list(map(int, rest.split()))
    return neg


def load_mafengwo(data_dir: str) -> dict:
    """
    Carga todos los ficheros del dataset Mafengwo y devuelve un dict con:
      group_members, group_train, group_test, group_neg,
      user_train, user_test, user_neg, user_follow,
      all_items (set), n_users, n_items, n_groups
    """
    group_members: Dict[int, List[int]] = {}
    with open(os.path.join(data_dir, 'groupMember.txt')) as f:
        for line in f:
            gid_str, members_str = line.strip().split(' ', 1)
            group_members[int(gid_str)] = list(map(int, members_str.split(',')))

    group_train = _load_pairwise(os.path.join(data_dir, 'groupRatingTrain.txt'))
    group_test  = _load_pairwise(os.path.join(data_dir, 'groupRatingTest.txt'))
    user_train  = _load_pairwise(os.path.join(data_dir, 'userRatingTrain.txt'))
    user_test   = _load_pairwise(os.path.join(data_dir, 'userRatingTest.txt'))

    group_neg = _load_negatives(os.path.join(data_dir, 'groupRatingNegative.txt'))
    user_neg  = _load_negatives(os.path.join(data_dir, 'userRatingNegative.txt'))

    user_follow: Dict[int, List[int]] = defaultdict(list)
    with open(os.path.join(data_dir, 'userFollow.txt')) as f:
        for line in f:
            uid_str, followees_str = line.strip().split(':', 1)
            user_follow[int(uid_str)] = list(map(int, followees_str.split()))

    all_users = (
        {u for u, _ in user_train}
        | {u for u, _ in user_test}
        | {m for ms in group_members.values() for m in ms}
    )
    all_items = {i for _, i in group_train + group_test + user_train + user_test}

    return dict(
        group_members=group_members,
        group_train=group_train,
        group_test=group_test,
        group_neg=group_neg,
        user_train=user_train,
        user_test=user_test,
        user_neg=user_neg,
        user_follow=dict(user_follow),
        all_items=all_items,             # <-- incluido para el split de validación
        n_users=max(all_users) + 1,
        n_items=max(all_items) + 1,
        n_groups=max(group_members.keys()) + 1,
    )


# --------------------------------------------------------------
# 2.  SPLIT TRAIN / VALIDATION  (negativos FIJOS)
# --------------------------------------------------------------

def split_train_validation(
    interactions: List[Tuple[int, int]],
    all_items: Optional[Set[int]] = None,
    item_history: Optional[Dict[int, Set[int]]] = None,
    n_neg_val: int = 100,  # <-- Eliminamos val_ratio, fijamos a 100 negativos
    seed: int = 42,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], Dict[Tuple[int, int], List[int]]]:
    """
    Divide interacciones usando protocolo Leave-One-Out.
    Extrae exactamente 1 ítem (el último) por entidad para validación.
    """
    rng = random.Random(seed)

    if all_items is None:
        all_items = {i for _, i in interactions}
    all_items_list = sorted(all_items)

    by_entity: Dict[int, List[int]] = defaultdict(list)
    for eid, iid in interactions:
        by_entity[eid].append(iid)

    train_split: List[Tuple[int, int]] = []
    val_split:   List[Tuple[int, int]] = []
    val_negatives: Dict[Tuple[int, int], List[int]] = {}

    for eid, items in by_entity.items():
        # Si la entidad solo tiene 1 interacción, no podemos quitarle nada. 
        # Va entero a train y no participa en validación.
        if len(items) <= 1:
            train_split.append((eid, items[0]))
            continue

        # LEAVE-ONE-OUT: El último ítem va para validación, el resto a train
        val_item = items[-1]
        tr_items = items[:-1]

        for iid in tr_items:
            train_split.append((eid, iid))
        
        val_split.append((eid, val_item))

        # Excluir TODO lo que la entidad ha visto
        if item_history is not None:
            seen = item_history.get(eid, set())
        else:
            seen = set(items)

        candidates = [x for x in all_items_list if x not in seen]

        # Muestrear negativos fijos para validación
        if len(candidates) >= n_neg_val:
            negs = rng.sample(candidates, n_neg_val)
        else:
            negs = rng.choices(candidates, k=n_neg_val)
            
        val_negatives[(eid, val_item)] = negs

    return train_split, val_split, val_negatives

# --------------------------------------------------------------
# 3.  DATASETS PYTORCH — ENTRENAMIENTO (BPR)
# --------------------------------------------------------------

class UserItemDataset(Dataset):
    def __init__(
        self,
        interactions: List[Tuple[int, int]],
        n_items: int,
        user_history: Dict[int, set] = None,
    ):
        self.interactions = interactions
        self.n_items = n_items
        if user_history is None:
            user_history = defaultdict(set)
            for u, i in interactions:
                user_history[u].add(i)
        self.user_history = user_history

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx):
        user, pos_item = self.interactions[idx]
        neg_item = random.randint(1, self.n_items - 1)
        while neg_item in self.user_history[user]:
            neg_item = random.randint(1, self.n_items - 1)
        return (
            torch.tensor(user,     dtype=torch.long),
            torch.tensor(pos_item, dtype=torch.long),
            torch.tensor(neg_item, dtype=torch.long),
        )


class GroupItemDataset(Dataset):
    def __init__(
        self,
        interactions: List[Tuple[int, int]],
        group_members: Dict[int, List[int]],
        n_items: int,
        group_history: Dict[int, set] = None,
    ):
        self.interactions  = interactions
        self.group_members = group_members
        self.n_items       = n_items
        if group_history is None:
            group_history = defaultdict(set)
            for g, i in interactions:
                group_history[g].add(i)
        self.group_history = group_history

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx):
        group, pos_item = self.interactions[idx]
        members = torch.tensor(self.group_members[group], dtype=torch.long)
        neg_item = random.randint(1, self.n_items - 1)
        while neg_item in self.group_history[group]:
            neg_item = random.randint(1, self.n_items - 1)
        return (
            members,
            torch.tensor(pos_item, dtype=torch.long),
            torch.tensor(neg_item, dtype=torch.long),
        )


def group_collate_fn(batch):
    members_list, pos_items, neg_items = zip(*batch)
    max_len = max(m.size(0) for m in members_list)
    B = len(members_list)
    members_pad  = torch.zeros(B, max_len, dtype=torch.long)
    members_mask = torch.zeros(B, max_len, dtype=torch.bool)
    for i, m in enumerate(members_list):
        members_pad[i, :m.size(0)]  = m
        members_mask[i, :m.size(0)] = True
    return members_pad, members_mask, torch.stack(pos_items), torch.stack(neg_items)


# --------------------------------------------------------------
# 4.  DATASET DE EVALUACIÓN
# --------------------------------------------------------------

class EvalDataset(Dataset):
    def __init__(
        self,
        test_pairs: List[Tuple[int, int]],
        negatives:  Dict[Tuple[int, int], List[int]],
        group_members: Dict[int, List[int]] = None,
        mode: str = 'user',
    ):
        assert mode in ('user', 'group')
        self.mode          = mode
        self.group_members = group_members
        self.samples = [
            (eid, pos, negatives[(eid, pos)])
            for eid, pos in test_pairs
            if (eid, pos) in negatives
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        eid, pos_item, neg_items = self.samples[idx]
        pos_t = torch.tensor(pos_item, dtype=torch.long)
        neg_t = torch.tensor(neg_items, dtype=torch.long)
        if self.mode == 'user':
            return torch.tensor(eid, dtype=torch.long), pos_t, neg_t
        else:
            members = torch.tensor(self.group_members[eid], dtype=torch.long)
            return members, pos_t, neg_t


def group_eval_collate_fn(batch):
    members_list, pos_items, neg_items = zip(*batch)
    max_len = max(m.size(0) for m in members_list)
    B = len(members_list)
    members_pad  = torch.zeros(B, max_len, dtype=torch.long)
    members_mask = torch.zeros(B, max_len, dtype=torch.bool)
    for i, m in enumerate(members_list):
        members_pad[i, :m.size(0)]  = m
        members_mask[i, :m.size(0)] = True
    return members_pad, members_mask, torch.stack(pos_items), torch.stack(neg_items)


# --------------------------------------------------------------
# 5.  FACTORY — build_dataloaders
# --------------------------------------------------------------

def build_dataloaders(
    data: dict,
    batch_size_user:  int   = 256,
    batch_size_group: int   = 256,
    batch_size_eval:  int   = 256,
    num_workers:      int   = 0,
    n_neg_val:        int   = 100,
    seed:             int   = 42,
) -> dict:
    """
    Construye los seis DataLoaders: user/group x train/val/test.

    La validación usa negativos FIJOS muestreados una sola vez,
    excluyendo el historial completo (train + test) de cada entidad.

    Retorna un dict con claves:
      user_train, group_train,
      user_val,   group_val,
      user_test,  group_test,
      splits          -> pares exactos y negativos de cada split
    """
    all_items = data['all_items']

    # -- Historial completo (train + test) para excluir negativos "falsos" --
    # Un ítem que el usuario/grupo visitó en test NO debe aparecer como negativo
    # en la validación, aunque en el momento del split aún no lo "conocíamos".
    user_full_history: Dict[int, Set[int]] = defaultdict(set)
    for u, i in data['user_train'] + data['user_test']:
        user_full_history[u].add(i)

    group_full_history: Dict[int, Set[int]] = defaultdict(set)
    for g, i in data['group_train'] + data['group_test']:
        group_full_history[g].add(i)

    # -- Split con negativos fijos -------------------------------------------
    user_train_split, user_val_split, user_val_neg = split_train_validation(
        data['user_train'],
        all_items=all_items,
        item_history=user_full_history,
        n_neg_val=n_neg_val,
        seed=seed,
    )
    group_train_split, group_val_split, group_val_neg = split_train_validation(
        data['group_train'],
        all_items=all_items,
        item_history=group_full_history,
        n_neg_val=n_neg_val,
        seed=seed,
    )

    # -- Historial de train para el muestreo negativo en BPR -----------------
    user_train_history: Dict[int, Set[int]] = defaultdict(set)
    for u, i in user_train_split:
        user_train_history[u].add(i)
    # para que no se puede devolver ítem de test como negativo durante el entrenamiento de usuario    
    for u, i in data['user_test']: 
        user_train_history[u].add(i)
        
    group_train_history: Dict[int, Set[int]] = defaultdict(set)
    for g, i in group_train_split:
        group_train_history[g].add(i)
    # Lo mismo que en usuario, para grupo no se puede devolver ítem de test como negativo durante el entrenamiento de grupo
    for g, i in data['group_test']:         
        group_train_history[g].add(i)

    # -- Datasets -------------------------------------------------------------
    user_train_ds  = UserItemDataset(user_train_split,  data['n_items'], user_train_history)
    group_train_ds = GroupItemDataset(group_train_split, data['group_members'], data['n_items'], group_train_history)

    user_val_ds    = EvalDataset(user_val_split,  user_val_neg,  mode='user')
    group_val_ds   = EvalDataset(group_val_split, group_val_neg, group_members=data['group_members'], mode='group')

    user_test_ds   = EvalDataset(data['user_test'], data['user_neg'],  mode='user')
    group_test_ds  = EvalDataset(data['group_test'], data['group_neg'], group_members=data['group_members'], mode='group')

    # -- DataLoaders ----------------------------------------------------------
    kw_train = dict(num_workers=num_workers, pin_memory=True, drop_last=False)
    kw_eval  = dict(num_workers=num_workers, shuffle=False)

    return {
        'user_train':  DataLoader(user_train_ds,  batch_size=batch_size_user,  shuffle=True, **kw_train),
        'group_train': DataLoader(group_train_ds, batch_size=batch_size_group, shuffle=True,
                                  collate_fn=group_collate_fn, **kw_train),
        'user_val':    DataLoader(user_val_ds,    batch_size=batch_size_eval,  **kw_eval),
        'group_val':   DataLoader(group_val_ds,   batch_size=batch_size_eval,
                                  collate_fn=group_eval_collate_fn, **kw_eval),
        'user_test':   DataLoader(user_test_ds,   batch_size=batch_size_eval,  **kw_eval),
        'group_test':  DataLoader(group_test_ds,  batch_size=batch_size_eval,
                                  collate_fn=group_eval_collate_fn, **kw_eval),
        'splits': {
            'user_train':    user_train_split,
            'user_val':      user_val_split,
            'group_train':   group_train_split,
            'group_val':     group_val_split,
            'user_val_neg':  user_val_neg,
            'group_val_neg': group_val_neg,
        },
    }
