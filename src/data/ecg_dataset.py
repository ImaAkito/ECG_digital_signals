import os, json, numpy as np, pandas as pd, torch
from typing import Any, List, Dict
from torch.utils.data import Dataset

def _read_json(p: str) -> Dict[str, Any]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def _sex_to_float(x: int) -> float:
    return 0.0 if x == 0 else (1.0 if x == 1 else 0.5)

def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default

def _qa_to_feats(qa: Any) -> List[float]:
    if not isinstance(qa, dict): return [0.0,0.0,0.0,0.0]
    vals = {"nan_ratio":[], "drift_rms":[], "snr_db":[], "power_50hz_db":[]}
    for _, d in qa.items():
        if isinstance(d, dict):
            vals["nan_ratio"].append(_safe_float(d.get("nan_ratio",0.0)))
            vals["drift_rms"].append(_safe_float(d.get("drift_rms",0.0)))
            vals["snr_db"].append(_safe_float(d.get("snr_db",0.0)))
            vals["power_50hz_db"].append(_safe_float(d.get("power_50hz_db",0.0)))
    def m(a): return float(np.mean(a)) if len(a)>0 else 0.0
    return [m(vals["nan_ratio"]), m(vals["drift_rms"]), m(vals["snr_db"]), m(vals["power_50hz_db"])]

class ECGDataset(Dataset):
    """
    Возвращает:
      x: FloatTensor [12, T]
      meta: FloatTensor [11] = [sex, age_norm, axis_onehot(5), qa(4)]
      y_bin: FloatTensor [1]
      y_grp: FloatTensor [G]
      y_code: FloatTensor [C]
    """
    def __init__(self, index_csv: str, split: str, label_space_json: str, lead_dropout_prob: float = 0.2):
        assert split in ("train","val","test")
        self.df = pd.read_csv(index_csv)
        self.df = self.df[self.df["split"]==split].reset_index(drop=True)
        if self.df.empty: raise RuntimeError(f"{index_csv}: пусто для split={split}")
        with open(label_space_json,"r",encoding="utf-8") as f:
            ls = json.load(f)
        self.groups: List[str] = ls["groups"]
        self.code_to_idx: Dict[str,int] = ls["code_to_idx"]
        self.axis_classes: List[str] = ls.get("axis_classes", ["LAD","NORMAL","RAD","EXTREME","INDET"])
        self.n_groups = len(self.groups)
        self.n_codes  = len(self.code_to_idx)
        self.lead_dropout_prob = float(lead_dropout_prob)
        self.norm_group_index = next((i for i,g in enumerate(self.groups) if str(g).upper()=="NORM"), None)

    def __len__(self): return len(self.df)

    def _ybin_from_groups(self, y_groups: np.ndarray) -> float:
        if self.norm_group_index is None:
            return float(1.0 if np.any(y_groups>0.0) else 0.0)
        is_norm = y_groups[self.norm_group_index] > 0.0
        has_other = np.any(np.delete(y_groups, self.norm_group_index) > 0.0)
        if has_other: return 1.0
        return 0.0 if is_norm else 1.0

    def _lead_dropout(self, x: np.ndarray) -> np.ndarray:
        if self.lead_dropout_prob<=0.0 or np.random.rand()>self.lead_dropout_prob: return x
        L = x.shape[0]
        n_drop = np.random.randint(1, min(5,L+1))
        idx = np.random.choice(np.arange(L), size=n_drop, replace=False)
        x = x.copy(); x[idx,:]=0.0
        return x

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        x = np.load(str(row["path_npy"])).astype(np.float32)         # [12,T]
        js = _read_json(str(row["path_json"]))
        meta = js["meta"]
        sex = _sex_to_float(int(meta.get("sex",-1)))
        age = _safe_float(meta.get("age_norm",-1.0), -1.0)
        axis_oh = meta.get("axis_onehot",[0,0,0,0,1]);
        if not isinstance(axis_oh,list) or len(axis_oh)!=5: axis_oh=[0,0,0,0,1]
        qa = _qa_to_feats(meta.get("quality",{}))
        meta_vec = np.array([sex, age] + axis_oh + qa, dtype=np.float32) # [11]

        y_code = np.array(js["y_codes_idxed"], dtype=np.float32)
        y_grp  = np.array(js["y_groups"], dtype=np.float32)
        y_bin  = np.array([self._ybin_from_groups(y_grp)], dtype=np.float32)
        x = self._lead_dropout(x)
        return (torch.from_numpy(x), torch.from_numpy(meta_vec),
                torch.from_numpy(y_bin), torch.from_numpy(y_grp), torch.from_numpy(y_code))
