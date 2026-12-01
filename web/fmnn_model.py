import glob
import json
import os
import re
import tempfile
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd


FEATURE_COLS = ['TBC HK', 'TBC TL', 'Số TC Đạt', 'Số TC F', 'Kỳ xét']


def get_project_root() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.abspath(os.path.join(here, '..')),
        os.path.abspath(os.getcwd()),
        os.path.abspath(os.path.join(os.getcwd(), '..')),
    ]
    for cand in candidates:
        if os.path.exists(os.path.join(cand, 'datasets', 'processed')):
            return cand
    return candidates[0]


def find_best_params(result_path: str, prefix: str, default_theta: float, default_gamma: float) -> Tuple[float, float, float]:
    b_theta, b_gamma, b_f1 = default_theta, default_gamma, -1.0
    if not os.path.exists(result_path):
        return b_theta, b_gamma, b_f1
    for fpath in glob.glob(os.path.join(result_path, f'{prefix}_theta_*_gamma_*.txt')):
        m_name = re.search(rf'{prefix}_theta_([0-9.]+)_gamma_([0-9.]+)\.txt$', os.path.basename(fpath))
        if not m_name:
            continue
        t_val, g_val = float(m_name.group(1)), float(m_name.group(2))
        with open(fpath, 'r', encoding='utf-8') as f_in:
            for line in f_in:
                if line.strip().startswith('TB 10-F'):
                    parts = [p.strip().replace('%', '') for p in line.split('|')]
                    if len(parts) >= 5:
                        f1_val = float(parts[4])
                        if f1_val > b_f1:
                            b_f1, b_theta, b_gamma = f1_val, t_val, g_val
    return b_theta, b_gamma, b_f1


class Hyperbox:
    def __init__(self, box_id: int, x: np.ndarray, class_label: Union[int, str]):
        self.box_id = box_id
        self.v = np.asarray(x, dtype=float).copy()
        self.w = np.asarray(x, dtype=float).copy()
        self.class_label = class_label
        self.expanded_count = 1

    @property
    def n_features(self) -> int:
        return len(self.v)

    @property
    def center(self) -> np.ndarray:
        return (self.v + self.w) / 2.0

    def calculate_membership(self, x: np.ndarray, gamma: float = 1.0) -> float:
        x = np.asarray(x, dtype=float)
        upper_violation = np.minimum(1.0, np.maximum(0.0, gamma * (x - self.w)))
        lower_violation = np.minimum(1.0, np.maximum(0.0, gamma * (self.v - x)))
        total_dim = float(np.sum((1.0 - upper_violation) + (1.0 - lower_violation)))
        return total_dim / (2.0 * self.n_features)

    def can_expand(self, x: np.ndarray, theta: float, epsilon: float = 1e-12) -> bool:
        x = np.asarray(x, dtype=float)
        temp_v = np.minimum(self.v, x)
        temp_w = np.maximum(self.w, x)
        new_size_sum = float(np.sum(temp_w - temp_v))
        return new_size_sum <= (self.n_features * theta + epsilon)

    def expand(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=float)
        self.v = np.minimum(self.v, x)
        self.w = np.maximum(self.w, x)
        self.expanded_count += 1

    def denormalized_bounds(self, x_min: np.ndarray, x_max: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        real_v = self.v * (x_max - x_min) + x_min
        real_w = self.w * (x_max - x_min) + x_min
        return real_v, real_w

    def to_rule_string(
        self,
        feature_names: Optional[List[str]] = None,
        class_names: Optional[Dict] = None,
        x_min: Optional[np.ndarray] = None,
        x_max: Optional[np.ndarray] = None,
    ) -> str:
        if feature_names is None:
            feature_names = [f"Đặc trưng {i + 1}" for i in range(self.n_features)]

        if x_min is not None and x_max is not None:
            real_v, real_w = self.denormalized_bounds(x_min, x_max)
            fmt = ".2f"
        else:
            real_v, real_w = self.v, self.w
            fmt = ".3f"

        conditions = [
            f"{real_v[i]:{fmt}} <= {feature_names[i]} <= {real_w[i]:{fmt}}"
            for i in range(self.n_features)
        ]
        label_text = class_names.get(self.class_label, str(self.class_label)) if class_names else str(self.class_label)
        return f"NẾU {' VÀ '.join(conditions)} THÌ {label_text} (Hộp #{self.box_id}, N={self.expanded_count})"


class FuzzyMinMaxClassifier:
    def __init__(
        self,
        theta: float = 0.12,
        gamma: float = 1.0,
        theta_per_class: Optional[Dict[Union[int, str], float]] = None,
        epsilon: float = 1e-12,
    ):
        self.theta = theta
        self.gamma = gamma
        self.theta_per_class = theta_per_class
        self.epsilon = epsilon
        self.hyperboxes: List[Hyperbox] = []

    def _get_theta(self, label) -> float:
        if self.theta_per_class is not None and label in self.theta_per_class:
            return float(self.theta_per_class[label])
        return self.theta

    def _create_hyperbox(self, x: np.ndarray, label) -> Hyperbox:
        new_box = Hyperbox(box_id=len(self.hyperboxes), x=x, class_label=label)
        self.hyperboxes.append(new_box)
        return new_box

    def _find_overlap_dimension_and_case(self, box_j: Hyperbox, box_k: Hyperbox) -> Optional[Tuple[int, int]]:
        overlap_candidates = []
        for i in range(box_j.n_features):
            vj, wj = box_j.v[i], box_j.w[i]
            vk, wk = box_k.v[i], box_k.w[i]

            if wj < vk - self.epsilon or wk < vj - self.epsilon:
                return None
            if abs(wj - vk) <= self.epsilon and vj < vk - self.epsilon:
                return None
            if abs(wk - vj) <= self.epsilon and vk < vj - self.epsilon:
                return None

            if vj < vk - self.epsilon and vk <= wj + self.epsilon and wj < wk - self.epsilon:
                overlap_candidates.append((wj - vk, i, 1))
            elif vk < vj - self.epsilon and vj <= wk + self.epsilon and wk < wj - self.epsilon:
                overlap_candidates.append((wk - vj, i, 2))
            elif vj <= vk + self.epsilon and wk <= wj + self.epsilon and (wj - vj) >= (wk - vk) - self.epsilon:
                overlap_candidates.append((min(wk - vj, wj - vk), i, 3))
            elif vk <= vj + self.epsilon and wj <= wk + self.epsilon:
                overlap_candidates.append((min(wj - vk, wk - vj), i, 4))
            else:
                return None

        if not overlap_candidates:
            return None

        positive = [c for c in overlap_candidates if c[0] > self.epsilon]
        target = positive if positive else overlap_candidates
        target.sort(key=lambda t: t[0])
        _, delta, case = target[0]
        return delta, case

    def _contract(self, box_j: Hyperbox, box_k: Hyperbox, delta: int, case: int) -> None:
        vj, wj = box_j.v[delta], box_j.w[delta]
        vk, wk = box_k.v[delta], box_k.w[delta]

        if case == 1:
            mid = (wj + vk) / 2.0
            box_j.w[delta] = mid
            box_k.v[delta] = mid
        elif case == 2:
            mid = (wk + vj) / 2.0
            box_k.w[delta] = mid
            box_j.v[delta] = mid
        elif case == 3:
            if abs(vj - vk) <= self.epsilon and abs(wj - wk) <= self.epsilon:
                mid = (vj + wj) / 2.0
                box_j.w[delta] = mid
                box_k.v[delta] = mid
            elif (wk - vj) < (wj - vk):
                box_j.v[delta] = wk
            else:
                box_j.w[delta] = vk
        elif case == 4:
            if abs(vj - vk) <= self.epsilon and abs(wj - wk) <= self.epsilon:
                mid = (vj + wj) / 2.0
                box_k.w[delta] = mid
                box_j.v[delta] = mid
            elif (wj - vk) < (wk - vj):
                box_k.v[delta] = wj
            else:
                box_k.w[delta] = vj

    def _resolve_overlap(self, box_j: Hyperbox, box_k: Hyperbox) -> bool:
        if box_j.class_label == box_k.class_label:
            return False
        overlap_result = self._find_overlap_dimension_and_case(box_j, box_k)
        if overlap_result is None:
            return False
        delta, case = overlap_result
        self._contract(box_j, box_k, delta, case)
        return True

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FuzzyMinMaxClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.hyperboxes = []

        for x, label in zip(X, y):
            if not self.hyperboxes:
                self._create_hyperbox(x, label)
                continue

            same_class_boxes = [b for b in self.hyperboxes if b.class_label == label]
            if same_class_boxes:
                same_class_boxes.sort(key=lambda b: b.calculate_membership(x, self.gamma), reverse=True)

            expanded_box = None
            theta_label = self._get_theta(label)
            for box in same_class_boxes:
                if box.can_expand(x, theta_label, self.epsilon):
                    box.expand(x)
                    expanded_box = box
                    break

            if expanded_box is None:
                expanded_box = self._create_hyperbox(x, label)

            for other_box in self.hyperboxes:
                if other_box.box_id != expanded_box.box_id:
                    self._resolve_overlap(expanded_box, other_box)
        return self

    def predict_one_with_details(self, x: np.ndarray) -> Tuple[Union[int, str], float, Hyperbox]:
        x = np.asarray(x, dtype=float)
        memberships = np.array([box.calculate_membership(x, self.gamma) for box in self.hyperboxes])
        max_mem = float(np.max(memberships))
        candidate_indices = np.flatnonzero(np.abs(memberships - max_mem) <= self.epsilon)

        if len(candidate_indices) == 1:
            best_box = self.hyperboxes[int(candidate_indices[0])]
        else:
            dists = [float(np.linalg.norm(self.hyperboxes[int(idx)].center - x)) for idx in candidate_indices]
            best_box = self.hyperboxes[int(candidate_indices[int(np.argmin(dists))])]
        return best_box.class_label, max_mem, best_box

    def predict_one(self, x: np.ndarray):
        label, _, _ = self.predict_one_with_details(x)
        return label

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            return np.array([self.predict_one(X)])
        return np.array([self.predict_one(x) for x in X])


class AcademicWarningPipeline:
    CLASS_MAPPING = {6: "Xuất sắc", 5: "Giỏi", 4: "Khá", 3: "Trung bình", 2: "Yếu", 1: "Kém"}
    WARNING_MAPPING = {0: "Bình thường", 1: "Cảnh báo học tập"}

    def __init__(
        self,
        theta_hl: float = 0.2,
        theta_cb: float = 0.15,
        gamma_hl: float = 1.0,
        gamma_cb: float = 1.0,
        random_state: int = 42,
    ):
        self.theta_hl = theta_hl
        self.theta_cb = theta_cb
        self.gamma_hl = gamma_hl
        self.gamma_cb = gamma_cb
        self.model_hocluc = FuzzyMinMaxClassifier(theta=theta_hl, gamma=gamma_hl)
        self.model_canhbao = FuzzyMinMaxClassifier(
            theta=theta_cb,
            gamma=gamma_cb,
            theta_per_class={0: theta_cb * 0.8, 1: theta_cb * 1.2},
        )
        self.x_min = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        self.x_max = np.array([4.0, 4.0, 141.0, 19.0, 7.0])
        self.feature_names = list(FEATURE_COLS)
        self.random_state = random_state

    def _fit_scaler(self, X_raw: np.ndarray):
        data_min = np.min(X_raw, axis=0)
        data_max = np.max(X_raw, axis=0)
        self.x_min = np.array([0.0, 0.0, min(0.0, data_min[2]), min(0.0, data_min[3]), min(1.0, data_min[4])])
        self.x_max = np.array([4.0, 4.0, max(141.0, data_max[2]), max(19.0, data_max[3]), max(7.0, data_max[4])])

    def scale_features(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        scaled = (X - self.x_min) / (self.x_max - self.x_min + 1e-12)
        return np.clip(scaled, 0.0, 1.0)

    def fit(self, X_raw: np.ndarray, y_hocluc: np.ndarray, y_canhbao: np.ndarray) -> "AcademicWarningPipeline":
        self._fit_scaler(X_raw)
        X_norm = self.scale_features(X_raw)

        self.model_hocluc.fit(X_norm, y_hocluc)

        idx_low = np.flatnonzero(y_hocluc <= 2)
        if len(idx_low) == 0:
            return self

        X_low = X_norm[idx_low]
        y_cb_low = y_canhbao[idx_low]
        idx_cb = np.flatnonzero(y_cb_low == 1)
        idx_norm = np.flatnonzero(y_cb_low == 0)

        if len(idx_cb) > 0:
            rng = np.random.default_rng(self.random_state)
            X_cb_orig = X_low[idx_cb]
            y_cb_orig = y_cb_low[idx_cb]

            X_jitter_list = [X_cb_orig]
            y_jitter_list = [y_cb_orig]
            noise_scale = np.array([0.015, 0.015, 0.010, 0.015, 0.0])

            for _ in range(5):
                noise = rng.normal(loc=0.0, scale=noise_scale, size=X_cb_orig.shape)
                X_aug = np.clip(X_cb_orig + noise, 0.0, 1.0)
                zero_hk = X_cb_orig[:, 0] == 0.0
                zero_f = X_cb_orig[:, 3] == 0.0
                X_aug[zero_hk, 0] = 0.0
                X_aug[zero_f, 3] = 0.0
                X_jitter_list.append(X_aug)
                y_jitter_list.append(y_cb_orig)

            X_stage2 = np.vstack(X_jitter_list + [X_low[idx_norm]])
            y_stage2 = np.concatenate(y_jitter_list + [y_cb_low[idx_norm]])
        else:
            X_stage2, y_stage2 = X_low, y_cb_low

        self.model_canhbao.fit(X_stage2, y_stage2)
        return self

    def predict_student(
        self,
        tbc_hk: float,
        tbc_tl: float,
        tc_dat: float,
        tc_f: float,
        ky_xet: int,
        use_rule_fallback: bool = True,
    ) -> Dict:
        sample_raw = np.array([[tbc_hk, tbc_tl, tc_dat, tc_f, ky_xet]], dtype=float)
        sample_norm = self.scale_features(sample_raw)[0]

        pred_hl_raw, hl_mem, hl_box = self.model_hocluc.predict_one_with_details(sample_norm)
        pred_hl = int(pred_hl_raw)
        hl_rule = hl_box.to_rule_string(self.feature_names, self.CLASS_MAPPING, self.x_min, self.x_max)

        is_warning_fmnn = 0
        cb_mem = None
        cb_box = None
        cb_rule = None
        stage2_activated = pred_hl <= 2

        if stage2_activated and len(self.model_canhbao.hyperboxes) > 0:
            pred_cb_raw, cb_mem, cb_box = self.model_canhbao.predict_one_with_details(sample_norm)
            is_warning_fmnn = int(pred_cb_raw)
            cb_rule = cb_box.to_rule_string(self.feature_names, self.WARNING_MAPPING, self.x_min, self.x_max)

        rule_warning = False
        rule_reasons: List[str] = []
        is_deferred_leave = (tbc_hk == 0.0 and tc_f == 0 and tc_dat > 0)

        if use_rule_fallback and not is_deferred_leave:
            if ky_xet == 1 and (tbc_hk < 0.80 or tc_f >= 9):
                rule_warning = True
                if tbc_hk < 0.80:
                    rule_reasons.append(f"Học kỳ 1 có TBC HK = {tbc_hk:.2f} < 0.80 (ngưỡng quy chế)")
                if tc_f >= 9:
                    rule_reasons.append(f"Học kỳ 1 có Số TC F = {int(tc_f)} >= 9 tín chỉ")
            if ky_xet > 1 and tbc_hk < 1.00 and tc_f > 0:
                rule_warning = True
                rule_reasons.append(f"Từ kỳ 2 trở đi có TBC HK = {tbc_hk:.2f} < 1.00 và phát sinh {int(tc_f)} TC F")
            if ky_xet > 1 and 0.0 < tbc_hk < 0.80:
                rule_warning = True
                rule_reasons.append(f"TBC HK = {tbc_hk:.2f} < 0.80 trong khi vẫn có học phần chấm điểm")

        final_warning = int(is_warning_fmnn or rule_warning)
        return {
            "pred_hocluc_code": pred_hl,
            "pred_hocluc_name": self.CLASS_MAPPING.get(pred_hl, "Không xác định"),
            "hocluc_membership": float(hl_mem),
            "hocluc_box_id": hl_box.box_id,
            "hocluc_box_count": hl_box.expanded_count,
            "hocluc_rule": hl_rule,
            "stage2_activated": stage2_activated,
            "is_warning_fmnn": is_warning_fmnn,
            "canhbao_membership": float(cb_mem) if cb_mem is not None else None,
            "canhbao_box_id": cb_box.box_id if cb_box is not None else None,
            "canhbao_box_count": cb_box.expanded_count if cb_box is not None else None,
            "canhbao_rule": cb_rule,
            "is_deferred_leave": is_deferred_leave,
            "rule_warning": rule_warning,
            "rule_reasons": rule_reasons,
            "is_warning": final_warning,
            "warning_label": self.WARNING_MAPPING[final_warning],
        }

    def predict_batch(self, X_raw: np.ndarray, use_rule_fallback: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        n = len(X_raw)
        preds_hl = np.zeros(n, dtype=int)
        preds_cb = np.zeros(n, dtype=int)
        for i in range(n):
            r = X_raw[i]
            res = self.predict_student(r[0], r[1], r[2], r[3], int(r[4]), use_rule_fallback=use_rule_fallback)
            preds_hl[i] = res["pred_hocluc_code"]
            preds_cb[i] = res["is_warning"]
        return preds_hl, preds_cb

    def export_rules_dataframe(self, stage: str = "canhbao") -> pd.DataFrame:
        if stage == "hocluc":
            boxes = self.model_hocluc.hyperboxes
            mapping = self.CLASS_MAPPING
        else:
            boxes = self.model_canhbao.hyperboxes
            mapping = self.WARNING_MAPPING

        rows = []
        for box in boxes:
            rv, rw = box.denormalized_bounds(self.x_min, self.x_max)
            rows.append({
                "Hộp #": box.box_id,
                "Nhãn": mapping.get(box.class_label, str(box.class_label)),
                "Số mẫu (N)": box.expanded_count,
                "TBC HK": f"[{rv[0]:.2f}, {rw[0]:.2f}]",
                "TBC TL": f"[{rv[1]:.2f}, {rw[1]:.2f}]",
                "Số TC Đạt": f"[{rv[2]:.0f}, {rw[2]:.0f}]",
                "Số TC F": f"[{rv[3]:.0f}, {rw[3]:.0f}]",
                "Kỳ xét": f"[{rv[4]:.0f}, {rw[4]:.0f}]",
                "Luật đầy đủ": box.to_rule_string(self.feature_names, mapping, self.x_min, self.x_max),
            })
        df_rules = pd.DataFrame(rows)
        if not df_rules.empty:
            df_rules = df_rules.sort_values(by="Số mẫu (N)", ascending=False).reset_index(drop=True)
        return df_rules


def load_cleaned_dataset(project_root: Optional[str] = None) -> pd.DataFrame:
    root = project_root or get_project_root()
    processed_dir = os.path.join(root, 'datasets', 'processed')
    parquet_path = os.path.join(processed_dir, 'cleaned_data.parquet')
    json_path = os.path.join(processed_dir, 'cleaned_data.json')
    if os.path.exists(parquet_path):
        return pd.read_parquet(parquet_path)
    if os.path.exists(json_path):
        return pd.read_json(json_path, orient='records')
    raise FileNotFoundError("Không tìm thấy cleaned_data.parquet hoặc cleaned_data.json trong datasets/processed.")


def load_benchmarks(project_root: Optional[str] = None) -> pd.DataFrame:
    root = project_root or get_project_root()
    result_path = os.path.join(root, 'results')
    records = []
    for fpath in glob.glob(os.path.join(result_path, 'benchmark_*.json')):
        with open(fpath, 'r', encoding='utf-8') as f:
            records.append(json.load(f))
    if not records:
        return pd.DataFrame()
    order = {'FMNN': 0, 'MH1': 1, 'MH2': 2, 'MH3': 3, 'MH4': 4, 'MH5': 5}
    records.sort(key=lambda r: order.get(r.get('model_id', ''), 99))
    return pd.DataFrame(records)


def get_or_train_pipeline(project_root: Optional[str] = None, force_retrain: bool = False) -> AcademicWarningPipeline:
    root = project_root or get_project_root()
    result_path = os.path.join(root, 'results')
    cache_candidates = [
        os.path.join(root, 'web', 'fmnn_pipeline.joblib'),
        os.path.join(tempfile.gettempdir(), 'fmnn_eduwarning_pipeline.joblib'),
    ]

    best_theta_hl, best_gamma_hl, _ = find_best_params(result_path, 'hocluc', 0.2, 1.0)
    best_theta_cb, best_gamma_cb, _ = find_best_params(result_path, 'canhbao', 0.15, 1.0)

    if not force_retrain:
        for cache_path in cache_candidates:
            if os.path.exists(cache_path):
                try:
                    cached = joblib.load(cache_path)
                    if (
                        getattr(cached, 'theta_hl', None) == best_theta_hl
                        and getattr(cached, 'gamma_hl', None) == best_gamma_hl
                        and getattr(cached, 'theta_cb', None) == best_theta_cb
                        and getattr(cached, 'gamma_cb', None) == best_gamma_cb
                    ):
                        return cached
                except Exception:
                    continue

    df = load_cleaned_dataset(root)
    df_train = df[df['split'] == 'train'].reset_index(drop=True)
    X_train = df_train[FEATURE_COLS].values.astype(float)
    y_hl_train = df_train['Học lực'].values.astype(int)
    y_cb_train = df_train['Cảnh báo'].values.astype(int)

    pipeline = AcademicWarningPipeline(
        theta_hl=best_theta_hl,
        theta_cb=best_theta_cb,
        gamma_hl=best_gamma_hl,
        gamma_cb=best_gamma_cb,
    )
    pipeline.fit(X_train, y_hl_train, y_cb_train)
    for cache_path in cache_candidates:
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            joblib.dump(pipeline, cache_path)
            break
        except OSError:
            continue
    return pipeline
