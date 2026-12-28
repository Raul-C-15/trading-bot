"""
Motor generic de Machine Learning (XGBoost V2 — Zero Data Leakage & Poartă Automată OOS)
pentru boții paraleli (Macro ETF și Crypto 24/7).
  - Extrage caracteristicile strict de pe lumânarea zilnică închisă (`signal_date`).
  - Include `StandardScaler` în `Pipeline`, fitat exclusiv pe fereastra `In-Sample` din fiecare fold.
  - Validează prin `TimeSeriesSplit` cronologic și activează filtrarea DOAR dacă modelul
    depășește pragul statistic Out-of-Sample (`ROC-AUC >= min_oos_auc` și `Precision >= Base WR`).
"""

import warnings
warnings.filterwarnings("ignore")

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

import config

DATA_DIR = config.BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

GENERIC_FEATURE_NAMES = [
    "rsi_14",
    "rsi_4",
    "close_to_ema20_pct",
    "close_to_sma50_pct",
    "volume_ratio_20d",
    "atr_pct",
    "roc_primary",
    "atr_contraction",
    "sma50_slope",
    "donchian_dist_pct",
]


def extract_generic_features(
    bar: pd.Series,
    roc_col: str = "ROC_60",
    donch_col: str = "Donchian_25",
) -> Optional[List[float]]:
    """Extrage vectorul cauzal de 10 caracteristici de pe o lumânare zilnică închisă."""
    try:
        close_p = float(bar["Close"])
        ema_20 = float(bar.get("EMA_20", np.nan))
        sma_50 = float(bar.get("SMA_50", np.nan))
        rsi_14 = float(bar.get("RSI_14", 50.0))
        rsi_4 = float(bar.get("RSI_4", 50.0))
        vol = float(bar.get("Volume", 0.0))
        vol_sma = float(bar.get("Volume_SMA_20", 0.0))
        atr_pct = float(bar.get("ATR_Pct", 2.5))
        roc_val = float(bar.get(roc_col, 0.0))
        atr_c = float(bar.get("ATR_Contraction", 1.0))
        slope_50 = float(bar.get("SMA_50_Slope", 0.0))
        donch = float(bar.get(donch_col, close_p))

        if close_p <= 0 or np.isnan(ema_20) or ema_20 <= 0 or np.isnan(sma_50) or sma_50 <= 0:
            return None

        vol_ratio = (vol / vol_sma) if (vol_sma > 0 and not np.isnan(vol_sma)) else 1.0
        donch_dist = ((close_p - donch) / donch * 100.0) if (donch > 0 and not np.isnan(donch)) else 0.0

        vals = [
            50.0 if np.isnan(rsi_14) else rsi_14,
            50.0 if np.isnan(rsi_4) else rsi_4,
            ((close_p - ema_20) / ema_20) * 100.0,
            ((close_p - sma_50) / sma_50) * 100.0,
            1.0 if np.isnan(vol_ratio) else vol_ratio,
            2.5 if np.isnan(atr_pct) else atr_pct,
            0.0 if np.isnan(roc_val) else roc_val,
            1.0 if (np.isnan(atr_c) or atr_c <= 0) else atr_c,
            0.0 if np.isnan(slope_50) else slope_50,
            donch_dist,
        ]
        if any(np.isnan(v) or np.isinf(v) for v in vals):
            return None
        return vals
    except Exception:
        return None


def _build_pipeline(scale_pos_weight: float = 1.0):
    from xgboost import XGBClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(
            max_depth=2,
            learning_rate=0.02,
            n_estimators=90,
            min_child_weight=5,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_alpha=0.5,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1,
        )),
    ])


class BotMLEngine:
    """Motor ML izolat pentru un bot paralel (`macro` sau `crypto`)."""

    def __init__(
        self,
        bot_id: str,
        min_samples: int = 40,
        min_oos_auc: float = 0.55,
        min_confidence: float = 0.53,
    ):
        self.bot_id = bot_id.lower().strip()
        self.model_path: Path = DATA_DIR / f"{self.bot_id}_ml_model.pkl"
        self.meta_path: Path = DATA_DIR / f"{self.bot_id}_ml_meta.json"
        self.min_samples = int(min_samples)
        self.min_oos_auc = float(min_oos_auc)
        self.min_confidence = float(min_confidence)
        self._model = None
        self._meta: Dict = {}
        self._ready = False
        self._load()

    def _load(self):
        try:
            import joblib
            if not self.model_path.exists() or not self.meta_path.exists():
                return
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if meta.get("features") != GENERIC_FEATURE_NAMES:
                return
            self._meta = meta
            self._model = joblib.load(self.model_path)
            self._ready = True
        except Exception:
            self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready and self._model is not None

    @property
    def meta(self) -> Dict:
        return self._meta

    @property
    def has_predictive_edge(self) -> bool:
        """True DOAR dacă modelul a depășit pragul statistic OOS (anti-zgomot)."""
        if not self.is_ready:
            return False
        auc = float(self._meta.get("cv_roc_auc_mean", 0.0))
        n_samp = int(self._meta.get("n_samples", 0))
        base_wr = float(self._meta.get("win_rate_pct", 50.0)) / 100.0
        prec = float(self._meta.get("cv_precision_mean", 0.0))
        return (n_samp >= self.min_samples) and (auc >= self.min_oos_auc) and (prec >= base_wr)

    def needs_training(self, max_age_days: int = 7) -> bool:
        if not self.is_ready:
            return True
        if max_age_days <= 0:
            return True
        trained_str = str(self._meta.get("trained_at", ""))
        if not trained_str:
            return True
        try:
            trained_dt = datetime.strptime(trained_str[:19], "%Y-%m-%d %H:%M:%S")
            return (datetime.now() - trained_dt).days > max_age_days
        except Exception:
            return True

    def train_from_samples(
        self,
        raw_samples: List[Tuple[pd.Timestamp, str, List[float], int]],
    ) -> Dict:
        """
        Antrenează și validează modelul strict cronologic prin `TimeSeriesSplit`.
        `raw_samples`: listă de `(signal_timestamp, sample_key, features, label)`.
        """
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import roc_auc_score, precision_score
        import joblib

        if not raw_samples:
            print(f"ℹ️ [{self.bot_id.upper()} ML] Nu există eșantioane de antrenare.")
            return {}

        raw_samples = sorted(raw_samples, key=lambda item: item[0])
        sample_keys = [s[1] for s in raw_samples]
        X = np.array([s[2] for s in raw_samples], dtype=np.float32)
        y = np.array([s[3] for s in raw_samples], dtype=np.int32)

        wins = int(np.sum(y == 1))
        losses = int(np.sum(y == 0))
        wr = round(wins / len(y) * 100.0, 1) if len(y) > 0 else 0.0
        final_scale = float(losses / wins) if (wins > 0 and losses > wins) else 1.0

        n_splits = 5 if len(X) >= 35 else max(2, min(4, len(X) // 8))
        auc_scores: List[float] = []
        precision_scores: List[float] = []
        oos_predictions: Dict[str, float] = {}

        if len(X) >= 12 and len(np.unique(y)) >= 2:
            tscv = TimeSeriesSplit(n_splits=n_splits)
            for train_idx, val_idx in tscv.split(X, y):
                X_tr, X_va = X[train_idx], X[val_idx]
                y_tr, y_va = y[train_idx], y[val_idx]
                if len(np.unique(y_tr)) < 2:
                    continue
                fw = int(np.sum(y_tr == 1))
                fl = int(np.sum(y_tr == 0))
                f_scale = float(fl / fw) if (fw > 0 and fl > fw) else 1.0

                pipe = _build_pipeline(scale_pos_weight=f_scale)
                pipe.fit(X_tr, y_tr)
                y_prob = pipe.predict_proba(X_va)[:, 1]
                y_pred = (y_prob >= self.min_confidence).astype(int)

                for idx_pos, prob_val in zip(val_idx, y_prob):
                    if idx_pos < len(sample_keys):
                        oos_predictions[sample_keys[idx_pos]] = round(float(prob_val), 4)

                if len(np.unique(y_va)) >= 2:
                    auc_scores.append(float(roc_auc_score(y_va, y_prob)))
                precision_scores.append(float(precision_score(y_va, y_pred, zero_division=0)))

        mean_auc = float(np.nanmean(auc_scores)) if auc_scores else 0.50
        std_auc = float(np.nanstd(auc_scores)) if auc_scores else 0.0
        mean_prec = float(np.mean(precision_scores)) if precision_scores else 0.0
        std_prec = float(np.std(precision_scores)) if precision_scores else 0.0

        has_edge = bool(
            len(X) >= self.min_samples
            and mean_auc >= self.min_oos_auc
            and (mean_prec * 100.0) >= wr
        )

        if len(np.unique(y)) >= 2:
            final_pipe = _build_pipeline(scale_pos_weight=final_scale)
            final_pipe.fit(X, y)
            joblib.dump(final_pipe, self.model_path)
            self._model = final_pipe
            self._ready = True

        meta = {
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "bot_id": self.bot_id,
            "model_type": "XGBClassifier_MultiBot_V1",
            "n_samples": len(X),
            "n_wins": wins,
            "n_losses": losses,
            "win_rate_pct": wr,
            "scale_pos_weight": round(final_scale, 4),
            "n_splits": n_splits,
            "cv_roc_auc_mean": round(mean_auc, 4),
            "cv_roc_auc_std": round(std_auc, 4),
            "cv_precision_mean": round(mean_prec, 4),
            "cv_precision_std": round(std_prec, 4),
            "has_predictive_edge": has_edge,
            "min_required_samples": self.min_samples,
            "min_required_oos_auc": self.min_oos_auc,
            "min_confidence": self.min_confidence,
            "features": GENERIC_FEATURE_NAMES,
            "oos_predictions": oos_predictions,
        }
        self.meta_path.write_text(json.dumps(meta, indent=4, ensure_ascii=False), encoding="utf-8")
        self._meta = meta

        edge_lbl = (
            "🟢 ACTIV (Edge OOS validat)"
            if has_edge
            else f"⚪ STANDBY NEUTRU (n={len(X)}, AUC={mean_auc:.3f} < {self.min_oos_auc:.2f} sau prec<WR)"
        )
        print(
            f"✅ [{self.bot_id.upper()} ML] Salvat | n={len(X)} | WR={wr:.1f}% | "
            f"OOS AUC={mean_auc:.3f} | Prec={mean_prec:.3f} | {edge_lbl}"
        )
        return meta

    def predict(
        self,
        bar: pd.Series,
        roc_col: str = "ROC_60",
        donch_col: str = "Donchian_25",
    ) -> Tuple[float, bool]:
        """Returnează `(confidence, is_confident)`. Când nu există edge OOS, returnează `(0.0, True)`."""
        if not self.has_predictive_edge:
            return 0.0, True
        feats = extract_generic_features(bar, roc_col=roc_col, donch_col=donch_col)
        if feats is None:
            return 0.0, True
        try:
            X = np.array(feats, dtype=np.float32).reshape(1, -1)
            conf = float(self._model.predict_proba(X)[0][1])
            return round(conf, 3), (conf >= self.min_confidence)
        except Exception:
            return 0.0, True

    def predict_for_backtest(self, sample_key: str) -> Tuple[float, bool]:
        """Folosește STRICT predicțiile `oos_predictions` din TimeSeriesSplit (zero leakage)."""
        if not self.has_predictive_edge:
            return 0.55, True
        oos_map = self._meta.get("oos_predictions", {})
        if sample_key in oos_map:
            conf = float(oos_map[sample_key])
            return round(conf, 3), (conf >= self.min_confidence)
        return 0.55, True

    def status_summary(self) -> str:
        if not self.is_ready:
            return "Neantrenat"
        auc = float(self._meta.get("cv_roc_auc_mean", 0.0))
        n = int(self._meta.get("n_samples", 0))
        mode = "ACTIV" if self.has_predictive_edge else "STANDBY"
        return f"{mode} (n={n}, AUC={auc:.3f})"
