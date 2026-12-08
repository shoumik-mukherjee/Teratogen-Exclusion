"""Live, offline demo for the Phase 1 screening models.

Run ``teratogen-screen demo`` from ``baseline/`` and open the printed URL.
The page scores a SMILES string through the same saved models and the same
fusion code path as the batch ``screen`` command.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from .config import ASSAYS
from .fusion import DISCLAIMER, score_frame

CORE_MODEL_DIR = "models"
MODULE_MODEL_DIR = "models/modules"
RESULTS_DIR = "results"

# Fixed seed so the display geometry is reproducible between runs.
STRUCTURE_SEED = 20240517

ENDPOINT_META: list[dict[str, Any]] = [
    {
        "key": "NR-ER",
        "label": "Estrogen receptor (NR-ER)",
        "group": "Core endocrine",
        "task": "binary",
        "column": "NR-ER_probability",
        "threshold": "NR-ER_threshold",
        "active": "NR-ER_active",
        "model": "NR-ER_model",
        "note": "Tox21 in-vitro estrogen-receptor pathway activity.",
    },
    {
        "key": "NR-ER-LBD",
        "label": "Estrogen receptor LBD",
        "group": "Core endocrine",
        "task": "binary",
        "column": "NR-ER-LBD_probability",
        "threshold": "NR-ER-LBD_threshold",
        "active": "NR-ER-LBD_active",
        "model": "NR-ER-LBD_model",
        "note": "Tox21 in-vitro ligand-binding-domain activity.",
    },
    {
        "key": "NR-Aromatase",
        "label": "Aromatase",
        "group": "Core endocrine",
        "task": "binary",
        "column": "NR-Aromatase_probability",
        "threshold": "NR-Aromatase_threshold",
        "active": "NR-Aromatase_active",
        "model": "NR-Aromatase_model",
        "note": "Tox21 in-vitro aromatase activity.",
    },
    {
        "key": "PR",
        "label": "Progesterone receptor (PR)",
        "group": "Extended endocrine",
        "task": "binary",
        "column": "PR_probability",
        "threshold": "PR_threshold",
        "active": "PR_active",
        "model": "PR_model",
        "note": "ToxCast human PR binding hit; small test set.",
    },
    {
        "key": "TERATOSCORE",
        "label": "Zebrafish developmental score",
        "group": "Developmental proxy",
        "task": "binary",
        "column": "TERATOSCORE_probability",
        "threshold": "TERATOSCORE_threshold",
        "active": "TERATOSCORE_active",
        "model": "TERATOSCORE_model",
        "note": "ToxCast zebrafish 144 hpf assay. Species proxy, not human teratogenicity.",
    },
    {
        "key": "BCF",
        "label": "Fish bioaccumulation (BCF)",
        "group": "Bioaccumulation",
        "task": "regression",
        "column": "BCF_logBCF",
        "model": "BCF_model",
        "note": "Predicted fish log10 BCF (L/kg), not human body burden.",
    },
    {
        "key": "CYP1A2_inhibition",
        "label": "CYP1A2 inhibition",
        "group": "CYP metabolism",
        "task": "binary",
        "column": "CYP1A2_inhibition_probability",
        "threshold": "CYP1A2_inhibition_threshold",
        "active": "CYP1A2_inhibition_active",
        "model": "CYP1A2_inhibition_model",
        "note": "Inhibition only; not a substrate or clearance call.",
    },
    {
        "key": "CYP3A4_inhibition",
        "label": "CYP3A4 inhibition",
        "group": "CYP metabolism",
        "task": "binary",
        "column": "CYP3A4_inhibition_probability",
        "threshold": "CYP3A4_inhibition_threshold",
        "active": "CYP3A4_inhibition_active",
        "model": "CYP3A4_inhibition_model",
        "note": "Inhibition only; not a substrate or clearance call.",
    },
    {
        "key": "CYP3A4_substrate",
        "label": "CYP3A4 substrate",
        "group": "CYP metabolism",
        "task": "binary",
        "column": "CYP3A4_substrate_probability",
        "threshold": "CYP3A4_substrate_threshold",
        "active": "CYP3A4_substrate_active",
        "model": "CYP3A4_substrate_model",
        "note": "Substrate status, reported separately from inhibition.",
    },
]

META_BY_KEY = {item["key"]: item for item in ENDPOINT_META}

COMPONENT_DEFS = [
    {
        "key": "endocrine",
        "label": "Endocrine",
        "weight": 0.35,
        "column": "endocrine_component",
        "detail": "max of NR-ER, NR-ER-LBD, NR-Aromatase and PR",
    },
    {
        "key": "teratogen",
        "label": "Developmental proxy",
        "weight": 0.35,
        "column": "teratogen_component",
        "detail": "zebrafish TERATOSCORE probability; not human teratogenicity",
    },
    {
        "key": "bcf",
        "label": "Bioaccumulation",
        "weight": 0.20,
        "column": "bcf_component",
        "detail": "fish logBCF mapped to 0-1; not PBPK or body burden",
    },
    {
        "key": "cyp_inhibition",
        "label": "CYP inhibition",
        "weight": 0.10,
        "column": "cyp_inhibition_component",
        "detail": "max of CYP1A2 and CYP3A4 inhibition",
    },
    {
        "key": "cyp_substrate",
        "label": "CYP3A4 substrate",
        "weight": None,
        "column": "cyp_substrate_component",
        "detail": "reported separately; not folded into the index",
    },
]

EXAMPLE_ORDER = [
    "genistein",
    "bisphenol_A",
    "tamoxifen",
    "caffeine",
    "atrazine",
    "thalidomide",
    "aspirin",
]


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    return float(value)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    return str(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _find_regulatory(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    for candidate in [
        Path("reports/regulatory_context.csv"),
        Path("../reports/regulatory_context.csv"),
    ]:
        if candidate.exists():
            return candidate
    return None


def _structure_payload(smiles: str) -> dict[str, Any]:
    """Build display-only 3D coordinates for one SMILES string.

    This is presentation geometry and nothing else. It never touches
    ``fusion.score_frame``, is never fed to a model, and has no effect on any
    prediction. When embedding fails the 2D depiction is returned instead;
    coordinates are never fabricated.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    empty = {"ok": True, "valid": False, "atoms": [], "bonds": [], "fallback_svg": None}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return empty

    target = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = STRUCTURE_SEED
    status = AllChem.EmbedMolecule(target, params)
    if status != 0:
        # One genuine retry: random starting coordinates help cage-like and
        # highly constrained structures that ETKDG cannot seed.
        retry = AllChem.ETKDGv3()
        retry.randomSeed = STRUCTURE_SEED
        retry.useRandomCoords = True
        status = AllChem.EmbedMolecule(target, retry)

    if status == 0 and target.GetNumConformers():
        try:
            AllChem.MMFFOptimizeMolecule(target)
        except Exception:  # pragma: no cover - MMFF lacks params for some atoms
            pass
        try:
            # Kekulised bond orders so aromatic rings read correctly on screen.
            Chem.Kekulize(target, clearAromaticFlags=True)
        except Exception:  # pragma: no cover - defensive
            pass

        conf = target.GetConformer()
        count = target.GetNumAtoms()
        raw = [conf.GetAtomPosition(index) for index in range(count)]
        cx = sum(point.x for point in raw) / count
        cy = sum(point.y for point in raw) / count
        cz = sum(point.z for point in raw) / count
        atoms = [
            {
                "element": target.GetAtomWithIdx(index).GetSymbol(),
                "x": round(raw[index].x - cx, 4),
                "y": round(raw[index].y - cy, 4),
                "z": round(raw[index].z - cz, 4),
            }
            for index in range(count)
        ]
        orders = {
            Chem.BondType.SINGLE: 1,
            Chem.BondType.DOUBLE: 2,
            Chem.BondType.TRIPLE: 3,
            Chem.BondType.AROMATIC: 1,
        }
        bonds = [
            {
                "a": bond.GetBeginAtomIdx(),
                "b": bond.GetEndAtomIdx(),
                "order": orders.get(bond.GetBondType(), 1),
            }
            for bond in target.GetBonds()
        ]
        return {
            "ok": True,
            "valid": True,
            "atoms": atoms,
            "bonds": bonds,
            "fallback_svg": None,
        }

    # Embedding failed: fall back to a flat depiction rather than invent a
    # geometry that was never computed.
    flat = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(flat)
    drawer = rdMolDraw2D.MolDraw2DSVG(560, 420)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, flat)
    drawer.FinishDrawing()
    return {
        "ok": True,
        "valid": True,
        "atoms": [],
        "bonds": [],
        "fallback_svg": drawer.GetDrawingText(),
    }


class DemoScorer:
    """Scores one molecule through the exact batch screening code path.

    ``score`` calls the same ``fusion.score_frame`` used by ``screen``, so the
    saved models, preprocessing, thresholds and fusion are identical. The
    benchmark table is loaded once at startup.
    """

    def __init__(
        self,
        data_dir: Path,
        model_dir: Path,
        module_model_dir: Path,
        results_dir: Path,
        regulatory_path: Path | None,
    ) -> None:
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.module_model_dir = module_model_dir
        self.results_dir = results_dir
        self.regulatory_path = regulatory_path
        self.benchmarks = self._load_benchmarks()
        self.examples = self._load_examples()

    def _load_examples(self) -> list[dict[str, str]]:
        path = Path("examples/example_input.csv")
        if not path.exists():
            return []
        table = pd.read_csv(path)
        if not {"name", "smiles"}.issubset(table.columns):
            return []
        rows = [
            {"name": str(row["name"]), "smiles": str(row["smiles"])}
            for _, row in table.iterrows()
        ]
        rank = {name: index for index, name in enumerate(EXAMPLE_ORDER)}
        rows.sort(key=lambda item: (rank.get(item["name"], 999), item["name"]))
        return rows

    def _load_benchmarks(self) -> list[dict[str, Any]]:
        path = self.results_dir / "benchmarks_all.csv"
        if not path.exists():
            return []
        table = pd.read_csv(path)
        selected = table[table["selected"].astype(bool)]
        rows: list[dict[str, Any]] = []
        for _, row in selected.iterrows():
            meta = META_BY_KEY.get(str(row["endpoint"]), {})
            if row["task"] == "binary":
                pos = _num(row.get("test_n_positive")) or 0.0
                neg = _num(row.get("test_n_negative")) or 0.0
                prevalence = pos / (pos + neg) if (pos + neg) else None
                rows.append(
                    {
                        "endpoint": row["endpoint"],
                        "label": meta.get("label", row["endpoint"]),
                        "task": "binary",
                        "model": row["model"],
                        "test_ap": _num(row.get("test_average_precision")),
                        "test_roc_auc": _num(row.get("test_roc_auc")),
                        "test_balanced_accuracy": _num(
                            row.get("test_balanced_accuracy")
                        ),
                        "test_f1": _num(row.get("test_f1")),
                        "prevalence": prevalence,
                        "test_n": _num(row.get("test_n")),
                    }
                )
            else:
                rows.append(
                    {
                        "endpoint": row["endpoint"],
                        "label": meta.get("label", row["endpoint"]),
                        "task": "regression",
                        "model": row["model"],
                        "test_r2": _num(row.get("test_r2")),
                        "test_mae": _num(row.get("test_mae")),
                        "test_rmse": _num(row.get("test_rmse")),
                        "test_pearson": _num(row.get("test_pearson")),
                        "test_n": _num(row.get("test_n")),
                    }
                )
        rank = {item["key"]: index for index, item in enumerate(ENDPOINT_META)}
        rows.sort(key=lambda item: rank.get(item["endpoint"], 999))
        return rows

    def _evidence_for(self, endpoint: str) -> dict[str, Any]:
        for row in self.benchmarks:
            if row["endpoint"] == endpoint:
                return {
                    key: value
                    for key, value in row.items()
                    if key not in {"endpoint", "label", "task", "model"}
                }
        return {}

    def score(self, name: str, smiles: str) -> dict[str, Any]:
        frame = pd.DataFrame([{"name": name or "custom", "smiles": smiles}])
        scored, _, missing = score_frame(
            frame,
            self.model_dir,
            self.module_model_dir,
            self.regulatory_path,
            assays=ASSAYS,
        )
        row = scored.iloc[0]
        valid = bool(row.get("valid_smiles", False))

        endpoints: list[dict[str, Any]] = []
        for meta in ENDPOINT_META:
            value = _num(row.get(meta["column"]))
            threshold = (
                _num(row.get(meta["threshold"])) if meta.get("threshold") else None
            )
            active = _num(row.get(meta.get("active"))) if meta.get("active") else None
            if not valid:
                call = "unknown"
            elif meta["task"] == "binary":
                call = "active" if active == 1.0 else "inactive"
            else:
                call = "predicted"
            endpoints.append(
                {
                    "key": meta["key"],
                    "label": meta["label"],
                    "group": meta["group"],
                    "task": meta["task"],
                    "value": value,
                    "threshold": threshold,
                    "call": call,
                    "model": _text(row.get(meta["model"])),
                    "note": meta["note"],
                    "evidence": self._evidence_for(meta["key"]),
                }
            )

        bcf_log = _num(row.get("BCF_logBCF"))
        component_values = {
            meta["key"]: _num(row.get(meta["column"])) for meta in COMPONENT_DEFS
        }
        components = []
        for meta in COMPONENT_DEFS:
            detail = meta["detail"]
            if meta["key"] == "bcf" and bcf_log is not None:
                low = _num(row.get("bcf_component_low_fat"))
                high = _num(row.get("bcf_component_high_fat"))
                detail = (
                    f"predicted logBCF {bcf_log:.2f}; "
                    f"low-fat scenario {low:.3f}, high-fat {high:.3f}"
                )
            components.append(
                {
                    "key": meta["key"],
                    "label": meta["label"],
                    "weight": meta["weight"],
                    "value": component_values[meta["key"]],
                    "detail": detail,
                    "in_index": meta["weight"] is not None,
                }
            )

        regulatory = {
            "matched": _num(row.get("regulatory_rfd_mg_kg_day")) is not None,
            "rfd": _num(row.get("regulatory_rfd_mg_kg_day")),
            "authority": _text(row.get("regulatory_authority")),
            "value_type": _text(row.get("regulatory_value_type")),
            "route": _text(row.get("regulatory_route")),
            "duration": _text(row.get("regulatory_duration")),
            "pod": _text(row.get("regulatory_pod")),
            "note": _text(row.get("regulatory_note")),
            "comparison": _text(row.get("regulatory_comparison")),
            "source_url": _text(row.get("regulatory_source_url")),
        }

        payload = {
            "ok": True,
            "valid": valid,
            "input": {
                "name": name or "custom",
                "smiles": smiles,
                "standardized": _text(row.get("smiles_std")),
            },
            "score": {
                "index": _num(row.get("composite_screening_index")),
                "band": _text(row.get("risk_band")) or "unknown",
                "driver": _text(row.get("dominant_driver")) or "unavailable",
                "available_components": int(
                    _num(row.get("available_components")) or 0
                ),
                "total_components": 4,
            },
            "components": components,
            "endpoints": endpoints,
            "regulatory": regulatory,
            "missing_modules": missing,
            "disclaimer": DISCLAIMER,
        }
        return _json_safe(payload)


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EVSEL - live screening demo</title>
<style>
:root{
  --paper:#f4f0e6;
  --card:#fffdf8;
  --ink:#14232b;
  --muted:#5d6b6f;
  --line:#ded6c5;
  --teal:#0d766e;
  --teal-dark:#0a5a55;
  --teal-soft:#e0f1ec;
  --coral:#bc5424;
  --coral-soft:#f8e5da;
  --amber:#a96d16;
  --amber-soft:#f7edd8;
  --shadow:0 18px 50px rgba(28,42,45,.08);
  --radius:18px;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;
  color:var(--ink);
  font-family:"Segoe UI",system-ui,-apple-system,BlinkMacSystemFont,sans-serif;
  background:
    radial-gradient(circle at 7% -4%, rgba(13,118,110,.12), transparent 34rem),
    radial-gradient(circle at 102% 8%, rgba(188,84,36,.09), transparent 32rem),
    var(--paper);
  min-height:100vh;
}
body::before{
  content:"";position:fixed;inset:0;pointer-events:none;opacity:.25;
  background-image:linear-gradient(rgba(20,35,43,.045) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(20,35,43,.045) 1px,transparent 1px);
  background-size:44px 44px;mask-image:linear-gradient(to bottom,#000,transparent 75%);
}
.page{position:relative;max-width:1340px;margin:0 auto;padding:28px 40px 64px}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:20px;padding-bottom:20px;border-bottom:1px solid rgba(20,35,43,.14)}
.brand{display:flex;align-items:center;gap:12px}
.mark{width:44px;height:44px;border-radius:13px;background:var(--ink);color:#f9f5ea;display:grid;place-items:center;font-family:Georgia,serif;font-size:19px;letter-spacing:-.06em}
.brand strong{display:block;font-size:15px;letter-spacing:.16em}
.brand span{display:block;font-size:11.5px;color:var(--muted);letter-spacing:.06em;margin-top:2px}
.topmeta{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:flex-end}
.live{display:inline-flex;align-items:center;gap:7px;font-size:12px;color:var(--teal-dark);background:var(--teal-soft);border:1px solid rgba(13,118,110,.2);padding:7px 11px;border-radius:999px}
.live i{width:7px;height:7px;border-radius:50%;background:var(--teal);box-shadow:0 0 0 4px rgba(13,118,110,.14)}
.pill{font-size:11.5px;color:var(--muted);border:1px solid var(--line);padding:7px 11px;border-radius:999px;background:rgba(255,253,248,.6)}
.hero{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(260px,.7fr);gap:40px;align-items:end;padding:52px 0 38px}
.eyebrow{margin:0 0 14px;font-size:11.5px;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:var(--teal)}
.hero h1{margin:0;font-size:clamp(42px,5.4vw,68px);line-height:.98;letter-spacing:-.045em;font-weight:750}
.hero h1 em{font-family:Georgia,"Times New Roman",serif;font-weight:400;color:var(--teal);letter-spacing:-.03em}
.lede{margin:20px 0 0;max-width:680px;font-size:16px;line-height:1.6;color:var(--muted)}
.hero-aside{border-left:2px solid var(--teal);padding:4px 0 4px 18px;font-size:12.5px;line-height:1.65;color:var(--muted)}
.hero-aside strong{display:block;color:var(--ink);font-size:12px;letter-spacing:.08em;text-transform:uppercase;margin-bottom:7px}
.workspace{display:grid;grid-template-columns:minmax(300px,390px) minmax(0,1fr);gap:20px;align-items:start}
.panel{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow)}
.input-panel{padding:24px;position:sticky;top:20px}
label{display:block;font-size:11px;font-weight:700;letter-spacing:.13em;text-transform:uppercase;color:var(--muted);margin:0 0 8px}
.field{margin-bottom:18px}
input,textarea{
  width:100%;border:1px solid #cfc6b4;border-radius:11px;background:#fffefb;color:var(--ink);
  padding:12px 13px;font:inherit;font-size:14px;outline:none;transition:border-color .15s,box-shadow .15s;
}
textarea{min-height:94px;resize:vertical;font-family:Consolas,"SFMono-Regular",monospace;font-size:13px;line-height:1.55}
input:focus,textarea:focus{border-color:var(--teal);box-shadow:0 0 0 3px rgba(13,118,110,.12)}
.hint{font-size:11.5px;color:var(--muted);margin:7px 0 0;line-height:1.45}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin-top:9px}
.chip{border:1px solid var(--line);background:#fffefb;color:var(--ink);border-radius:999px;padding:7px 11px;font:inherit;font-size:12px;cursor:pointer;transition:.15s}
.chip:hover{border-color:var(--teal);color:var(--teal-dark);background:var(--teal-soft)}
.chip.active{border-color:var(--teal);background:var(--teal);color:#fff}
.run{width:100%;border:0;border-radius:12px;background:var(--ink);color:#fffaf0;padding:14px 18px;font:inherit;font-size:14px;font-weight:700;letter-spacing:.01em;cursor:pointer;display:flex;align-items:center;justify-content:space-between;transition:.15s}
.run:hover{background:var(--teal-dark)}
.run:disabled{opacity:.62;cursor:wait}
.privacy{margin-top:14px;padding-top:14px;border-top:1px solid var(--line);font-size:11.5px;color:var(--muted);line-height:1.55}
.result-panel{padding:32px;min-height:580px;transition:opacity .15s}
.result-panel.loading{opacity:.55}
.empty{display:flex;flex-direction:column;justify-content:center;min-height:520px;max-width:560px}
.empty .kicker{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--teal);font-weight:700}
.empty h2{font-family:Georgia,serif;font-weight:400;font-size:34px;letter-spacing:-.02em;margin:10px 0 10px}
.empty p{color:var(--muted);line-height:1.65;font-size:14.5px}
.pipeline{display:flex;flex-wrap:wrap;gap:8px;margin-top:22px;align-items:center;font-size:11.5px;color:var(--muted)}
.pipeline span{border:1px solid var(--line);background:#fffefb;padding:7px 10px;border-radius:8px}
.pipeline b{color:var(--teal);font-size:14px}
.result-head{display:flex;align-items:flex-start;justify-content:space-between;gap:28px;padding-bottom:28px;border-bottom:1px solid var(--line)}
.result-kicker{font-size:11px;font-weight:700;letter-spacing:.15em;text-transform:uppercase;color:var(--muted)}
.compound{font-family:Georgia,serif;font-weight:400;font-size:30px;letter-spacing:-.02em;margin:5px 0 3px;word-break:break-word}
.smiles-line{font-family:Consolas,monospace;font-size:11.5px;color:var(--muted);word-break:break-all;max-width:520px}
.score-wrap{display:flex;align-items:center;gap:15px;flex-shrink:0}
.score-ring{--pct:0%;--band:var(--teal);width:132px;height:132px;border-radius:50%;background:conic-gradient(var(--band) var(--pct),#e8e1d3 0);display:grid;place-items:center;position:relative}
.score-ring::before{content:"";position:absolute;inset:11px;background:var(--card);border-radius:50%}
.score-ring div{position:relative;text-align:center}
.score-ring strong{display:block;font-size:35px;letter-spacing:-.05em;line-height:1;font-variant-numeric:tabular-nums}
.score-ring small{display:block;font-size:9.5px;letter-spacing:.13em;text-transform:uppercase;color:var(--muted);margin-top:5px}
.band{display:inline-block;border-radius:999px;padding:5px 10px;font-size:10.5px;font-weight:800;letter-spacing:.11em;text-transform:uppercase}
.band-high{background:var(--coral-soft);color:var(--coral)}
.band-moderate{background:var(--amber-soft);color:var(--amber)}
.band-low{background:var(--teal-soft);color:var(--teal-dark)}
.band-unknown{background:#ece8dd;color:var(--muted)}
.driver{font-size:12.5px;color:var(--muted);margin-top:9px}
.driver strong{color:var(--ink)}
.meta-row{display:flex;gap:9px;flex-wrap:wrap;margin:22px 0 26px}
.meta{font-size:11px;color:var(--muted);border:1px solid var(--line);border-radius:999px;padding:5px 9px;background:#fffefb}
.meta.warn{border-color:#e8c9b7;color:var(--coral);background:var(--coral-soft)}
.components{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-bottom:30px}
.comp{border:1px solid var(--line);border-radius:12px;padding:16px 17px;background:#fffefb}
.comp.wide{grid-column:span 2}
.comp-top{display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.comp-name{font-size:12px;font-weight:700}
.comp-val{font-size:17px;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.comp-bar{height:5px;border-radius:99px;background:#e9e2d4;margin:9px 0 7px;overflow:hidden}
.comp-bar i{display:block;height:100%;border-radius:99px;background:var(--teal)}
.comp-detail{font-size:10.5px;color:var(--muted);line-height:1.45}
.weight{font-size:10px;color:var(--teal-dark);background:var(--teal-soft);padding:2px 6px;border-radius:5px;margin-left:5px;white-space:nowrap}
.table-title{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin:0 0 12px}
.table-title h3{font-size:13px;letter-spacing:.06em;text-transform:uppercase;margin:0}
.table-title span{font-size:11px;color:var(--muted)}
.table-scroll{overflow-x:auto;border:1px solid var(--line);border-radius:12px}
table{width:100%;border-collapse:collapse;font-size:12.5px;min-width:620px}
th{font-size:10px;letter-spacing:.09em;text-transform:uppercase;color:var(--muted);text-align:left;padding:10px 11px;background:#f7f2e8;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:10px 11px;border-bottom:1px solid #ece6d9;vertical-align:top}
tr:last-child td{border-bottom:0}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.group-row td{background:#fbf8f1;font-size:10px;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:var(--teal-dark);padding-top:8px;padding-bottom:8px}
.call{font-size:10px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;border-radius:999px;padding:3px 7px;white-space:nowrap}
.call-active{background:var(--coral-soft);color:var(--coral)}
.call-inactive{background:var(--teal-soft);color:var(--teal-dark)}
.call-predicted{background:#ece8dd;color:var(--muted)}
.call-unknown{background:#ece8dd;color:var(--muted)}
.evidence{font-size:10.5px;color:var(--muted);white-space:nowrap}
.note-box{margin-top:18px;padding:13px 15px;border-radius:11px;border:1px solid var(--line);background:#fbf8f1;font-size:11.5px;line-height:1.55;color:var(--muted)}
.note-box strong{color:var(--ink)}
.note-box .rfd{font-size:16px;color:var(--ink);font-variant-numeric:tabular-nums}
.disclaimer{margin-top:12px;padding:13px 15px;border-radius:11px;border:1px solid #e9d2c2;background:var(--coral-soft);font-size:11.5px;line-height:1.55;color:#7a3a1e}
.error-box{padding:26px;border:1px solid #e9c7b6;background:var(--coral-soft);border-radius:12px;color:#7a3a1e;line-height:1.6}
.error-box strong{display:block;font-size:15px;margin-bottom:6px}
.evidence-section{margin-top:0;display:grid;grid-template-columns:minmax(0,1fr) minmax(300px,420px);gap:26px;align-items:start}
.evidence-card{padding:22px;background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow)}
.evidence-card h2{font-size:18px;letter-spacing:-.02em;margin:0 0 8px}
.evidence-card p{font-size:12.5px;line-height:1.6;color:var(--muted);margin:0}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:16px}
.stat{border:1px solid var(--line);border-radius:10px;padding:11px;background:#fffefb}
.stat strong{display:block;font-size:20px;letter-spacing:-.03em}
.stat span{font-size:10.5px;color:var(--muted)}
details{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:0 20px}
summary{cursor:pointer;padding:20px 0;font-size:13px;font-weight:700;list-style:none;display:flex;justify-content:space-between;align-items:center;gap:12px}
summary::-webkit-details-marker{display:none}
summary::after{content:"+";font-size:18px;color:var(--teal);font-weight:400}
details[open] summary::after{content:"-"}
.bench-table{font-size:11px;min-width:520px;margin-bottom:18px}
.bench-table th,.bench-table td{padding:8px 8px}
.footer{margin-top:46px;padding-top:18px;border-top:1px solid rgba(20,35,43,.14);display:flex;justify-content:space-between;gap:20px;color:var(--muted);font-size:11px;line-height:1.6}
.footer code{font-family:Consolas,monospace;color:var(--ink)}

/* ---- section navigation ------------------------------------------------ */
.tabbar{display:flex;gap:8px;flex-wrap:wrap;padding:22px 0 26px}
.tab{border:1px solid var(--line);background:#fffefb;color:var(--ink);border-radius:999px;padding:9px 16px;font:inherit;font-size:12.5px;cursor:pointer;transition:.15s}
.tab:hover{border-color:var(--teal);color:var(--teal-dark);background:var(--teal-soft)}
.tab[aria-selected="true"]{border-color:var(--teal);background:var(--teal);color:#fff}
.section{display:none}
.section.is-active{display:block;animation:sectionIn .22s ease-out both}
@keyframes sectionIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}

/* ---- hover: colour and depth only, never movement --------------------- */
.panel,.evidence-card,.comp,.structure,.sdg-card{transition:border-color .15s,box-shadow .15s}
.panel:hover,.evidence-card:hover,.comp:hover,.structure:hover,.sdg-card:hover{border-color:var(--teal);box-shadow:0 22px 56px rgba(28,42,45,.13)}
tbody tr:not(.group-row){transition:background .15s}
tbody tr:not(.group-row):hover{background:#fbf8f1}

/* ---- screen + result layout ------------------------------------------- */
.screen-wrap{max-width:560px}
.section .input-panel{position:static}
.result-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(330px,400px);gap:26px;align-items:start}

/* ---- at-a-glance ------------------------------------------------------- */
.glance{border:1px solid var(--line);background:#fbf8f1;border-radius:12px;padding:20px 22px;margin-bottom:28px}
.glance .glance-kicker{font-size:11px;font-weight:700;letter-spacing:.15em;text-transform:uppercase;color:var(--teal);margin-bottom:8px}
.glance p{margin:0;font-size:14px;line-height:1.6}
.glance .glance-sub{margin-top:9px;font-size:12px;color:var(--muted);line-height:1.55}
.glance-callout{margin-top:11px;padding:11px 13px;border-radius:10px;border:1px solid #e9d2c2;background:var(--coral-soft);color:#7a3a1e;font-size:11.5px;line-height:1.55}
.glance-callout strong{color:#7a3a1e}

/* ---- structure panel --------------------------------------------------- */
.structure{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:22px;position:sticky;top:20px}
.structure-head{display:flex;align-items:baseline;justify-content:space-between;gap:10px;margin-bottom:12px}
.structure-head h3{font-size:13px;letter-spacing:.06em;text-transform:uppercase;margin:0}
.mol-stage{position:relative;height:340px;border:1px solid var(--line);border-radius:12px;background:#fffefb;overflow:hidden}
.mol-stage canvas{display:block;width:100%;height:100%;cursor:grab;touch-action:none}
.mol-stage canvas.is-grabbing{cursor:grabbing}
.mol-stage canvas.is-over-atom{cursor:pointer}
.mol-fallback{position:absolute;inset:0;display:grid;place-items:center;padding:12px;background:#fffefb}
.mol-fallback[hidden]{display:none}
.mol-fallback svg{max-width:100%;max-height:100%;height:auto}
.mol-status{margin:10px 0 0;font-size:11px;color:var(--muted);line-height:1.45}
.mol-note{margin:8px 0 0;font-size:10.5px;color:var(--muted);line-height:1.45}

/* ---- why this exists (SDG 5) ------------------------------------------- */
.sdg-head{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:22px}
.sdg-badge{font-size:11.5px;font-weight:700;letter-spacing:.1em;color:var(--teal-dark);background:var(--teal-soft);border:1px solid rgba(13,118,110,.2);padding:7px 12px;border-radius:999px}
.sdg-head h2{font-family:Georgia,serif;font-weight:400;font-size:26px;letter-spacing:-.02em;margin:0}
.sdg-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(282px,1fr));gap:20px}
.sdg-card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:24px}
.sdg-card h3{font-family:Georgia,serif;font-weight:400;font-size:19px;letter-spacing:-.01em;margin:0 0 9px}
.sdg-card p{font-size:12.5px;line-height:1.65;color:var(--muted);margin:0 0 9px}
.sdg-card p:last-child{margin-bottom:0}
.sdg-explicit{margin-top:11px;padding:12px 14px;border-radius:10px;border:1px solid #e8d6ae;background:var(--amber-soft);color:#6f4710;font-size:11.5px;line-height:1.55}

@media(prefers-reduced-motion:reduce){
  html{scroll-behavior:auto}
  .section.is-active{animation:none}
}

@media(max-width:980px){
  .result-grid{grid-template-columns:1fr}
  .structure{position:static}
  .page{padding:20px 20px 40px}
  .hero{grid-template-columns:1fr;padding:38px 0 28px;gap:24px}
  .hero-aside{border-left:0;border-top:1px solid var(--line);padding:16px 0 0}
  .workspace{grid-template-columns:1fr}
  .input-panel{position:static}
  .evidence-section{grid-template-columns:1fr}
  .result-head{flex-direction:column}
  .score-wrap{align-self:flex-start}
}
@media(max-width:560px){
  .components{grid-template-columns:1fr}
  .comp.wide{grid-column:auto}
  .hero h1{font-size:40px}
  .result-panel{padding:20px}
  .topmeta .pill{display:none}
  .stats{grid-template-columns:1fr}
  .footer{flex-direction:column}
}
</style>
</head>
<body>
<div class="page">
  <header class="topbar">
    <div class="brand">
      <div class="mark">EV</div>
      <div><strong>EVSEL</strong><span>Teratogen exclusion screening</span></div>
    </div>
    <div class="topmeta">
      <span class="live"><i></i> local model</span>
      <span class="pill">Phase 1 · research prototype</span>
    </div>
  </header>

  <nav class="tabbar" role="tablist" aria-label="Sections">
    <button class="tab" type="button" role="tab" id="tab-screen" aria-controls="panel-screen" aria-selected="true" tabindex="0">Screen</button>
    <button class="tab" type="button" role="tab" id="tab-result" aria-controls="panel-result" aria-selected="false" tabindex="-1">Result</button>
    <button class="tab" type="button" role="tab" id="tab-evidence" aria-controls="panel-evidence" aria-selected="false" tabindex="-1">Evidence</button>
    <button class="tab" type="button" role="tab" id="tab-why" aria-controls="panel-why" aria-selected="false" tabindex="-1">Why this exists</button>
  </nav>

  <section class="section is-active" id="panel-screen" role="tabpanel" aria-labelledby="tab-screen">
  <section class="hero">
    <div>
      <p class="eyebrow">SMILES → measured-endpoint predictions → screening index</p>
      <h1>Type a chemical.<br><em>See what the models flag.</em></h1>
      <p class="lede">Nine models score structure against public endocrine, developmental, bioaccumulation and CYP endpoints. The composite index is a prioritisation heuristic for review — not a probability, not a pregnancy-risk score, and not a safety determination.</p>
    </div>
    <div class="hero-aside">
      <strong>What is live</strong>
      The actual saved Phase 1 models. Same preprocessing, thresholds and fusion code as the batch pipeline. Runs entirely offline on this machine.
    </div>
  </section>

  <div class="screen-wrap">
    <form class="panel input-panel" id="score-form">
      <div class="field">
        <label for="name">Chemical name <span style="text-transform:none;letter-spacing:0;font-weight:400">(optional)</span></label>
        <input id="name" name="name" autocomplete="off" placeholder="e.g. genistein">
      </div>
      <div class="field">
        <label for="smiles">SMILES structure</label>
        <textarea id="smiles" name="smiles" spellcheck="false" placeholder="O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)ccc12"></textarea>
        <p class="hint">Salts are stripped to the parent. Invalid structures are rejected, not silently scored.</p>
      </div>
      <div class="field">
        <label>Try an example</label>
        <div class="chips" id="examples"></div>
      </div>
      <button class="run" id="score-btn" type="submit"><span>Run model</span><span>→</span></button>
      <p class="privacy"><strong>Offline.</strong> Nothing is uploaded. Predictions are generated by the local saved models and are for research demonstration only.</p>
    </form>
  </div>
  </section>

  <section class="section" id="panel-result" role="tabpanel" aria-labelledby="tab-result">
  <div class="result-grid">
    <section class="panel result-panel" id="result" aria-live="polite">
      <div class="empty">
        <span class="kicker">Ready</span>
        <h2>Start with a molecule.</h2>
        <p>Pick an example or paste a SMILES string. The model returns measured-endpoint probabilities, a fish BCF estimate, the fusion index, and the benchmark evidence behind each endpoint.</p>
        <div class="pipeline"><span>SMILES</span><b>→</b><span>RDKit</span><b>→</b><span>8 classifiers + 1 regressor</span><b>→</b><span>screening index</span></div>
      </div>
    </section>

    <aside class="structure" id="structure-panel">
      <div class="structure-head">
        <h3>Structure</h3>
        <button class="chip" type="button" id="h-toggle" aria-pressed="false">Show H</button>
      </div>
      <div class="mol-stage" id="mol-stage">
        <canvas id="mol-canvas" aria-label="Three-dimensional ball-and-stick model of the scored structure"></canvas>
        <div class="mol-fallback" id="mol-fallback" hidden></div>
      </div>
      <p class="mol-status" id="mol-status">Run a molecule to build its geometry.</p>
      <p class="mol-note">Drag to rotate, scroll to zoom, hover an atom for its element. Geometry is an RDKit embedding for display only — it is not an input to any model and carries no prediction.</p>
    </aside>
  </div>
  </section>

  <section class="section" id="panel-evidence" role="tabpanel" aria-labelledby="tab-evidence">
  <section class="evidence-section">
    <div class="evidence-card">
      <h2>Benchmark evidence, built in</h2>
      <p>Every prediction comes from a model evaluated on a Bemis-Murcko scaffold-disjoint test split. Models and thresholds were selected on validation only; the test split was scored once. All nine saved models reload and reproduce their stored metrics.</p>
      <div class="stats">
        <div class="stat"><strong>9</strong><span>measured endpoints</span></div>
        <div class="stat"><strong>27</strong><span>model-endpoint pairs</span></div>
        <div class="stat"><strong>0</strong><span>scaffold overlaps</span></div>
      </div>
    </div>
    <details>
      <summary>Show held-out test performance <span style="font-weight:400;color:var(--muted);font-size:11px">selected model per endpoint</span></summary>
      <div class="table-scroll">
        <table class="bench-table" id="bench-table">
          <thead><tr><th>Endpoint</th><th>Model</th><th>Test metric</th><th>Test n</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </details>
  </section>
  </section>

  <section class="section" id="panel-why" role="tabpanel" aria-labelledby="tab-why">
    <div class="sdg-head">
      <span class="sdg-badge">SDG 5 · Gender Equality</span>
      <h2>The data gap this screen is built around</h2>
    </div>
    <div class="sdg-grid">
      <div class="sdg-card">
        <h3>The burden is not evenly shared</h3>
        <p>Endocrine-disrupting and developmental toxicants carry a disproportionate burden for women. Exposure concentrates in occupational settings such as <strong>textiles, cosmetics and agriculture</strong>, and pregnancy and lactation add routes of exposure and windows of susceptibility that other groups do not have.</p>
      </div>
      <div class="sdg-card">
        <h3>The gap itself is the problem</h3>
        <p><strong>No validated sex-specific or pregnancy-outcome toxicity dataset was available to train on.</strong> That absence is not a footnote to the SDG 5 problem — it is the problem. Women's health outcomes are systematically under-tested, so the data needed to model them does not exist to be modelled.</p>
      </div>
      <div class="sdg-card">
        <h3>What this tool contributes</h3>
        <p>It prioritises <strong>which chemicals justify that expensive female-specific testing</strong>, using endpoints that were actually measured.</p>
        <div class="sdg-explicit">To be explicit: this tool <strong>does not estimate female-specific risk</strong>. It produces no sex-specific, pregnancy-specific or lactation-specific output of any kind. It only ranks candidates for testing that has not yet been done.</div>
      </div>
    </div>
  </section>

  <footer class="footer">
    <div><strong>Research prototype.</strong> Not for clinical, regulatory or individual safety decisions. Read the caveats on each prediction.</div>
    <div><code>teratogen-screen demo</code> · local only</div>
  </footer>
</div>

<script>
const form = document.getElementById('score-form');
const smilesEl = document.getElementById('smiles');
const nameEl = document.getElementById('name');
const btn = document.getElementById('score-btn');
const result = document.getElementById('result');
const examplesEl = document.getElementById('examples');
let examples = [];
let benchmarks = [];
let activeExample = null;

const fmt = (value, digits = 3) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return Number(value).toFixed(digits);
};
const pct = (value) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return (Number(value) * 100).toFixed(1) + '%';
};
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
}[char]));
const bandClass = (band) => ['low', 'moderate', 'high'].includes(band) ? 'band-' + band : 'band-unknown';
const bandColor = (band) => band === 'high' ? '#bc5424' : band === 'moderate' ? '#a96d16' : band === 'low' ? '#0d766e' : '#8a8375';
const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/* Thalidomide as RDKit standardises it; used only to decide whether the
   documented failure-case callout is shown. */
const THALIDOMIDE_STD = 'O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1';
const isThalidomide = (data) => {
  const std = (data.input && data.input.standardized) || '';
  const name = (data.input && data.input.name) || '';
  return std === THALIDOMIDE_STD || /thalidomide/i.test(name);
};

function glanceBlock(data) {
  const score = data.score;
  const band = score.band;
  const driver = esc(String(score.driver || 'unavailable').replaceAll('_', ' '));
  let verdict;
  if (band === 'high' || band === 'moderate') {
    verdict = `<strong>Flagged for further testing${band === 'moderate' ? ', at lower priority' : ''}.</strong>
      This structure sits in the <strong>${esc(band)}</strong> band of this screen's prioritisation ordering,
      with <strong>${driver}</strong> as the largest contributing component.`;
  } else if (band === 'low') {
    verdict = `<strong>Not prioritised by this screen.</strong>
      The measured endpoints behind this index did not rank the structure for follow-up,
      with <strong>${driver}</strong> as its largest component.`;
  } else {
    verdict = `<strong>No band assigned.</strong> The index could not be formed from the available components.`;
  }
  const sub = band === 'low'
    ? 'A low index is not evidence of safety. It means this particular set of assays did not flag it, and these assays do not cover every mechanism.'
    : 'This is an ordering decision about what deserves testing next. It is not a statement that harm occurs, and not a statement about any dose.';
  const callout = isThalidomide(data)
    ? `<div class="glance-callout"><strong>Deliberate, visible failure case.</strong>
        Thalidomide is a known human teratogen and this screen still places it in the low band. The developmental
        component is a zebrafish 144 hpf assay proxy, and that proxy cannot represent all human developmental
        mechanisms — including the one that makes thalidomide harmful in humans. This is shown, not hidden.</div>`
    : '';
  return `<div class="glance">
    <div class="glance-kicker">At a glance</div>
    <p>${verdict}</p>
    <p class="glance-sub">${sub} Components available: ${score.available_components}/${score.total_components}.</p>
    ${callout}
  </div>`;
}

function renderExamples() {
  examplesEl.innerHTML = '';
  examples.forEach((example) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'chip';
    button.textContent = example.name.replaceAll('_', ' ');
    button.addEventListener('click', () => {
      smilesEl.value = example.smiles;
      nameEl.value = example.name;
      activeExample = example.name;
      examplesEl.querySelectorAll('.chip').forEach((chip) => chip.classList.remove('active'));
      button.classList.add('active');
      runScore({navigate: true});
    });
    examplesEl.appendChild(button);
  });
}

function evidenceText(endpoint) {
  const e = endpoint.evidence || {};
  if (endpoint.task === 'regression') {
    if (e.test_r2 === undefined) return '—';
    return `R² ${fmt(e.test_r2, 2)} · r ${fmt(e.test_pearson, 2)} · n ${e.test_n ?? '—'}`;
  }
  if (e.test_ap === undefined) return '—';
  return `AP ${fmt(e.test_ap, 2)} · ROC ${fmt(e.test_roc_auc, 2)} · n ${e.test_n ?? '—'}`;
}

function componentCard(component) {
  const value = component.value;
  const width = value === null || value === undefined ? 0 : Math.max(0, Math.min(100, Number(value) * 100));
  const weight = component.weight === null || component.weight === undefined
    ? '<span class="weight">separate</span>'
    : `<span class="weight">w ${fmt(component.weight, 2)}</span>`;
  return `<div class="comp ${component.in_index ? '' : 'wide'}">
    <div class="comp-top"><span class="comp-name">${esc(component.label)}${weight}</span><span class="comp-val">${fmt(value)}</span></div>
    <div class="comp-bar"><i style="width:${width}%"></i></div>
    <div class="comp-detail">${esc(component.detail)}</div>
  </div>`;
}

function endpointRows(endpoints) {
  let rows = '';
  let currentGroup = null;
  endpoints.forEach((endpoint) => {
    if (endpoint.group !== currentGroup) {
      currentGroup = endpoint.group;
      rows += `<tr class="group-row"><td colspan="5">${esc(currentGroup)}</td></tr>`;
    }
    const value = endpoint.task === 'regression'
      ? (endpoint.value === null ? '—' : fmt(endpoint.value, 2) + ' log₁₀ L/kg')
      : pct(endpoint.value);
    const threshold = endpoint.threshold === null || endpoint.threshold === undefined
      ? '' : `<div class="evidence">thr ${fmt(endpoint.threshold, 2)}</div>`;
    rows += `<tr>
      <td><strong>${esc(endpoint.label)}</strong><div class="evidence">${esc(endpoint.note)}</div></td>
      <td class="num">${value}${threshold}</td>
      <td><span class="call call-${esc(endpoint.call)}">${esc(endpoint.call)}</span><div class="evidence">${esc(endpoint.model || '—')}</div></td>
      <td class="evidence">${esc(evidenceText(endpoint))}</td>
      <td class="evidence">${endpoint.task === 'binary' ? (endpoint.evidence?.prevalence ? pct(endpoint.evidence.prevalence) : '—') : '—'}</td>
    </tr>`;
  });
  return rows;
}

function regulatoryBox(regulatory) {
  if (!regulatory) return '';
  if (!regulatory.matched) {
    return `<div class="note-box"><strong>Regulatory context</strong><br>${esc(regulatory.note || 'No curated RfD row for this chemical. Absence of an RfD is not evidence of safety.')}</div>`;
  }
  const rfd = regulatory.rfd === null ? 'No numeric RfD' : `${fmt(regulatory.rfd, 4)} mg/kg-day`;
  return `<div class="note-box">
    <strong>External regulatory context — not a comparison</strong><br>
    <span class="rfd">${rfd}</span> · ${esc(regulatory.authority || 'authority not recorded')}<br>
    ${esc(regulatory.value_type || '')}${regulatory.route ? ' · ' + esc(regulatory.route) : ''}${regulatory.duration ? ' / ' + esc(regulatory.duration) : ''}${regulatory.pod ? ' · POD ' + esc(regulatory.pod) : ''}<br>
    <span>${esc(regulatory.note || '')}</span>
  </div>`;
}

function renderResult(data) {
  if (!data.valid) {
    result.innerHTML = `<div class="error-box">
      <strong>Could not parse that SMILES.</strong>
      The structure was rejected before scoring, so no prediction was produced. Check the syntax and try again. Example: <code>CC(=O)Oc1ccccc1C(=O)O</code> (aspirin).
      <div class="hint" style="margin-top:10px">Input: ${esc(data.input.smiles || '')}</div>
    </div>`;
    return;
  }
  const score = data.score;
  const index = score.index;
  const pctValue = index === null ? 0 : Math.max(0, Math.min(100, Number(index) * 100));
  const color = bandColor(score.band);
  const name = data.input.name && data.input.name !== 'custom' ? data.input.name.replaceAll('_', ' ') : 'Custom molecule';
  const missing = (data.missing_modules || []).length
    ? `<span class="meta warn">${data.missing_modules.length} module(s) missing</span>` : '';
  const comps = data.components.filter((c) => c.in_index).map(componentCard).join('');
  const substrate = data.components.find((c) => !c.in_index);
  const validity = `<span class="meta">${score.available_components}/${score.total_components} components available</span>`;

  result.innerHTML = `
    ${glanceBlock(data)}
    <div class="result-head">
      <div>
        <div class="result-kicker">Composite screening index</div>
        <div class="compound">${esc(name)}</div>
        <div class="smiles-line">${esc(data.input.standardized || data.input.smiles)}</div>
        <div class="driver">Dominant driver: <strong>${esc(score.driver)}</strong></div>
      </div>
      <div class="score-wrap">
        <div class="score-ring" style="--pct:${pctValue}%;--band:${color}">
          <div><strong>${fmt(index)}</strong><small>unitless index</small></div>
        </div>
        <div><span class="band ${bandClass(score.band)}">${esc(score.band)}</span><div class="hint" style="max-width:120px">higher = more flags to review, not more toxic</div></div>
      </div>
    </div>
    <div class="meta-row">
      ${validity}
      <span class="meta">SMILES parsed</span>
      <span class="meta">not a validated risk score</span>
      ${missing}
    </div>
    <div class="components">${comps}${substrate ? componentCard(substrate) : ''}</div>
    <div class="table-title"><h3>Measured-endpoint predictions</h3><span>thresholds were fixed on validation only</span></div>
    <div class="table-scroll">
      <table>
        <thead><tr><th>Endpoint</th><th>Prediction</th><th>Call</th><th>Held-out test</th><th title="positive fraction of the labelled test set">POS.</th></tr></thead>
        <tbody>${endpointRows(data.endpoints)}</tbody>
      </table>
    </div>
    <div class="evidence" style="margin-top:6px">POS. = positive fraction of the labelled test set; it is context for AP, not a model output.</div>
    ${regulatoryBox(data.regulatory)}
    <div class="disclaimer">${esc(data.disclaimer)}</div>
  `;
}

/* ---------------------------------------------------------------- molecule
   Hand-written canvas 2D ball-and-stick: perspective projection, painter's
   algorithm, per-atom radial-gradient shading, depth lightening toward the
   paper background. Hovering an atom labels that atom's element only; there
   is no atom-level attribution anywhere in this pipeline and the viewer does
   not imply one. */
const molCanvas = document.getElementById('mol-canvas');
const molFallback = document.getElementById('mol-fallback');
const molStatus = document.getElementById('mol-status');
const hToggle = document.getElementById('h-toggle');
const molCtx = molCanvas ? molCanvas.getContext('2d') : null;

const CPK = {
  H: '#cfc9bb', C: '#46525e', N: '#2f55c8', O: '#cf3a2f', S: '#b99a10',
  P: '#d07b1f', F: '#2f9e78', Cl: '#3f9e3f', Br: '#8a4320', I: '#7a37a8',
  B: '#c98f8f', Si: '#a98762', Se: '#c4830f', Na: '#6d62c9', K: '#5b43ad',
  Ca: '#37ab37', Fe: '#c2651b', Zn: '#6f8192', Mg: '#28a828'
};
const RADII = {
  H: 0.23, C: 0.33, N: 0.31, O: 0.30, S: 0.40, P: 0.40, F: 0.27,
  Cl: 0.38, Br: 0.42, I: 0.47, B: 0.33, Si: 0.40, Se: 0.42
};
const PAPER = '#fffefb';
const atomColor = (el) => CPK[el] || '#8a6fb0';
const atomRadius = (el) => RADII[el] || 0.34;

/* Accepts '#rgb', '#rrggbb' or 'rgb(r,g,b)'. mix() returns an rgb() string and
   its result is routinely fed back into mix(), so both forms must parse. */
function hexToRgb(color) {
  const text = String(color).trim();
  const fn = text.match(/^rgba?\(([^)]+)\)$/i);
  if (fn) {
    const parts = fn[1].split(',').map((v) => parseFloat(v));
    return [parts[0] || 0, parts[1] || 0, parts[2] || 0];
  }
  let h = text.replace('#', '');
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  const out = [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  return out.map((v) => (Number.isFinite(v) ? v : 0));
}
function mix(a, b, t) {
  const x = hexToRgb(a), y = hexToRgb(b);
  const k = Math.max(0, Math.min(1, Number(t) || 0));
  const c = x.map((v, i) => Math.max(0, Math.min(255, Math.round(v + (y[i] - v) * k))));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

const mol = {
  atoms: [], bonds: [], yaw: 0.6, pitch: 0.22, zoom: 1, fit: 60,
  showH: false, hover: -1, pts: [], raf: null, dragging: false,
  lastX: 0, lastY: 0, lastInput: 0, w: 0, h: 0, dpr: 1
};

function molResize() {
  if (!molCanvas) return;
  const rect = molCanvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  mol.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  mol.w = rect.width;
  mol.h = rect.height;
  molCanvas.width = Math.round(rect.width * mol.dpr);
  molCanvas.height = Math.round(rect.height * mol.dpr);
  molFit();
  molDraw();
}

function molFit() {
  if (!mol.atoms.length || !mol.w) { mol.fit = 60; mol.span = 1; return; }
  let span = 0.0001;
  mol.atoms.forEach((a) => {
    if (!mol.showH && a.element === 'H') return;
    const d = Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z) + atomRadius(a.element);
    if (d > span) span = d;
  });
  mol.span = span;
  /* The camera is pushed back by the molecule's own radius. An atom out at
     the silhouette edge sits at depth CAMERA, so its magnification is
     FOCAL/CAMERA, not the FOCAL/9 of an atom pointed straight at the viewer.
     0.42 absorbs the ~10% peak between those two cases. Fitting this way is
     rotation-independent, so the model never rescales as it spins. */
  mol.fit = (Math.min(mol.w, mol.h) * 0.42) / (span * (11 / (9 + span)));
}

function molProject() {
  const cy = Math.cos(mol.yaw), sy = Math.sin(mol.yaw);
  const cp = Math.cos(mol.pitch), sp = Math.sin(mol.pitch);
  const unit = mol.fit * mol.zoom;
  const FOCAL = 11, CAMERA = 9 + (mol.span || 1);
  return mol.atoms.map((a) => {
    const x1 = a.x * cy + a.z * sy;
    const z1 = -a.x * sy + a.z * cy;
    const y2 = a.y * cp - z1 * sp;
    const z2 = a.y * sp + z1 * cp;
    const depth = Math.max(0.6, z2 + CAMERA);
    const s = FOCAL / depth;
    return {
      sx: mol.w / 2 + x1 * s * unit,
      sy: mol.h / 2 - y2 * s * unit,
      z: z2, scale: s,
      r: atomRadius(a.element) * s * unit,
      element: a.element,
      hidden: !mol.showH && a.element === 'H'
    };
  });
}

function molDraw() {
  if (!molCtx || !mol.w) return;
  molCtx.setTransform(mol.dpr, 0, 0, mol.dpr, 0, 0);
  molCtx.clearRect(0, 0, mol.w, mol.h);
  if (!mol.atoms.length) return;

  const pts = molProject();
  mol.pts = pts;
  const visible = pts.filter((p) => !p.hidden);
  let zmin = Infinity, zmax = -Infinity;
  visible.forEach((p) => { if (p.z < zmin) zmin = p.z; if (p.z > zmax) zmax = p.z; });
  const zrange = (zmax - zmin) || 1;
  /* distant atoms sit closer to the paper colour than near ones */
  const fade = (z) => 0.52 * ((z - zmin) / zrange);

  const items = [];
  mol.bonds.forEach((b) => {
    const pa = pts[b.a], pb = pts[b.b];
    if (!pa || !pb || pa.hidden || pb.hidden) return;
    items.push({ z: (pa.z + pb.z) / 2, kind: 'bond', b, pa, pb });
  });
  pts.forEach((p, i) => { if (!p.hidden) items.push({ z: p.z, kind: 'atom', p, i }); });
  items.sort((m, n) => n.z - m.z);

  items.forEach((item) => {
    if (item.kind === 'bond') {
      const { pa, pb, b } = item;
      const dx = pb.sx - pa.sx, dy = pb.sy - pa.sy;
      const len = Math.sqrt(dx * dx + dy * dy) || 1;
      const nx = -dy / len, ny = dx / len;
      const width = Math.max(1.5, 0.1 * mol.fit * mol.zoom * ((pa.scale + pb.scale) / 2));
      const mx = (pa.sx + pb.sx) / 2, my = (pa.sy + pb.sy) / 2;
      const offsets = b.order === 1 ? [0] : b.order === 2
        ? [-width * 0.6, width * 0.6] : [-width, 0, width];
      molCtx.lineCap = 'round';
      molCtx.lineWidth = b.order === 1 ? width : width * 0.5;
      offsets.forEach((off) => {
        const ox = nx * off, oy = ny * off;
        molCtx.strokeStyle = mix(mix(atomColor(pa.element), '#000000', 0.12), PAPER, fade(pa.z));
        molCtx.beginPath();
        molCtx.moveTo(pa.sx + ox, pa.sy + oy);
        molCtx.lineTo(mx + ox, my + oy);
        molCtx.stroke();
        molCtx.strokeStyle = mix(mix(atomColor(pb.element), '#000000', 0.12), PAPER, fade(pb.z));
        molCtx.beginPath();
        molCtx.moveTo(mx + ox, my + oy);
        molCtx.lineTo(pb.sx + ox, pb.sy + oy);
        molCtx.stroke();
      });
    } else {
      const p = item.p;
      const r = Math.max(1.2, p.r);
      let base = mix(atomColor(p.element), PAPER, fade(p.z));
      if (item.i === mol.hover) base = mix(base, '#ffffff', 0.22);
      const grad = molCtx.createRadialGradient(
        p.sx - r * 0.34, p.sy - r * 0.4, r * 0.08, p.sx, p.sy, r * 1.05
      );
      grad.addColorStop(0, mix(base, '#ffffff', 0.5));
      grad.addColorStop(0.45, base);
      grad.addColorStop(1, mix(base, '#000000', 0.3));
      molCtx.beginPath();
      molCtx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
      molCtx.fillStyle = grad;
      molCtx.fill();
      molCtx.lineWidth = Math.max(0.5, r * 0.06);
      molCtx.strokeStyle = 'rgba(20,35,43,.28)';
      molCtx.stroke();
    }
  });

  if (mol.hover >= 0 && pts[mol.hover] && !pts[mol.hover].hidden) {
    const p = pts[mol.hover];
    const label = p.element;
    molCtx.font = '11px "Segoe UI",system-ui,sans-serif';
    const tw = molCtx.measureText(label).width;
    const bw = tw + 14, bh = 20;
    let bx = p.sx + p.r + 7, by = p.sy - bh / 2;
    if (bx + bw > mol.w - 2) bx = p.sx - p.r - 7 - bw;
    if (by < 2) by = 2;
    if (by + bh > mol.h - 2) by = mol.h - 2 - bh;
    molCtx.beginPath();
    if (molCtx.roundRect) { molCtx.roundRect(bx, by, bw, bh, 6); } else { molCtx.rect(bx, by, bw, bh); }
    molCtx.fillStyle = '#fffdf8';
    molCtx.fill();
    molCtx.lineWidth = 1;
    molCtx.strokeStyle = '#ded6c5';
    molCtx.stroke();
    molCtx.fillStyle = '#14232b';
    molCtx.textBaseline = 'middle';
    molCtx.fillText(label, bx + 7, by + bh / 2);
  }
}

function molTick() {
  if (!mol.atoms.length) { mol.raf = null; return; }
  if (!mol.dragging && Date.now() - mol.lastInput > 2200) mol.yaw += 0.0042;
  molDraw();
  mol.raf = window.requestAnimationFrame(molTick);
}
function molStart() {
  if (reduceMotion) { molDraw(); return; }
  if (mol.raf === null && !document.hidden) mol.raf = window.requestAnimationFrame(molTick);
}
function molStop() {
  if (mol.raf !== null) { window.cancelAnimationFrame(mol.raf); mol.raf = null; }
}

function molHitTest(ev) {
  const rect = molCanvas.getBoundingClientRect();
  const x = ev.clientX - rect.left, y = ev.clientY - rect.top;
  let best = -1, bestZ = Infinity;
  mol.pts.forEach((p, i) => {
    if (p.hidden) return;
    const d = Math.hypot(x - p.sx, y - p.sy);
    if (d <= Math.max(3, p.r) && p.z < bestZ) { best = i; bestZ = p.z; }
  });
  return best;
}

function molSet(data) {
  mol.atoms = (data.atoms || []).map((a) => ({
    element: String(a.element || 'C'), x: +a.x || 0, y: +a.y || 0, z: +a.z || 0
  }));
  mol.bonds = (data.bonds || []).map((b) => ({
    a: b.a | 0, b: b.b | 0, order: Math.max(1, Math.min(3, (b.order | 0) || 1))
  }));
  mol.yaw = 0.6; mol.pitch = 0.22; mol.zoom = 1; mol.hover = -1;
  molResize();
  molStart();
}

function molClear(message) {
  molStop();
  mol.atoms = []; mol.bonds = []; mol.pts = []; mol.hover = -1;
  molFallback.hidden = true;
  molFallback.innerHTML = '';
  molDraw();
  if (molStatus) molStatus.textContent = message || '';
}

/* RDKit writes this SVG locally from the submitted SMILES, but it is still
   markup entering the page: take a plain <svg> only and drop anything
   scriptable. */
function safeSvg(raw) {
  if (typeof raw !== 'string') return null;
  const start = raw.indexOf('<svg');
  if (start < 0) return null;
  let text = raw.slice(start);
  if (/<script|<foreignObject|javascript:/i.test(text)) return null;
  return text.replace(/\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, '');
}

async function loadStructure(smiles) {
  if (!molCanvas) return;
  molClear('Building geometry…');
  try {
    const response = await fetch('/api/structure', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({smiles}),
    });
    const data = await response.json();
    if (!data || !data.ok || !data.valid) { molClear('No structure to display.'); return; }
    if (data.atoms && data.atoms.length) {
      molFallback.hidden = true;
      molFallback.innerHTML = '';
      molSet(data);
      const heavy = data.atoms.filter((a) => a.element !== 'H').length;
      molStatus.textContent = `${data.atoms.length} atoms · ${heavy} heavy · ${data.bonds.length} bonds`;
    } else {
      const svg = safeSvg(data.fallback_svg);
      molClear('');
      if (svg) {
        molFallback.innerHTML = svg;
        molFallback.hidden = false;
        molStatus.textContent = '3D embedding failed for this structure — showing the 2D depiction instead.';
      } else {
        molStatus.textContent = 'Structure could not be rendered.';
      }
    }
    syncHToggle();
  } catch (error) {
    molClear('Structure service unavailable.');
  }
}

function syncHToggle() {
  if (!hToggle) return;
  const has = mol.atoms.some((a) => a.element === 'H');
  hToggle.disabled = !has;
  hToggle.setAttribute('aria-pressed', mol.showH ? 'true' : 'false');
  hToggle.classList.toggle('active', mol.showH);
  hToggle.textContent = mol.showH ? 'Hide H' : 'Show H';
}

if (molCanvas) {
  molCanvas.addEventListener('pointerdown', (ev) => {
    if (!mol.atoms.length) return;
    mol.dragging = true;
    mol.lastX = ev.clientX; mol.lastY = ev.clientY; mol.lastInput = Date.now();
    molCanvas.classList.add('is-grabbing');
    if (molCanvas.setPointerCapture) { try { molCanvas.setPointerCapture(ev.pointerId); } catch (e) {} }
    ev.preventDefault();
  });
  molCanvas.addEventListener('pointermove', (ev) => {
    if (!mol.atoms.length) return;
    if (mol.dragging) {
      mol.yaw += (ev.clientX - mol.lastX) * 0.009;
      mol.pitch += (ev.clientY - mol.lastY) * 0.009;
      const limit = Math.PI / 2 - 0.02;
      mol.pitch = Math.max(-limit, Math.min(limit, mol.pitch));
      mol.lastX = ev.clientX; mol.lastY = ev.clientY; mol.lastInput = Date.now();
      if (reduceMotion) molDraw();
      return;
    }
    const hit = molHitTest(ev);
    molCanvas.classList.toggle('is-over-atom', hit >= 0);
    if (hit !== mol.hover) { mol.hover = hit; molDraw(); }
  });
  molCanvas.addEventListener('pointerleave', () => {
    if (mol.hover !== -1) { mol.hover = -1; molDraw(); }
    molCanvas.classList.remove('is-over-atom');
  });
  window.addEventListener('pointerup', () => {
    mol.dragging = false;
    mol.lastInput = Date.now();
    molCanvas.classList.remove('is-grabbing');
  });
  molCanvas.addEventListener('wheel', (ev) => {
    if (!mol.atoms.length) return;
    ev.preventDefault();
    mol.zoom = Math.max(0.4, Math.min(4, mol.zoom * (ev.deltaY > 0 ? 0.9 : 1.1)));
    mol.lastInput = Date.now();
    if (reduceMotion) molDraw();
  }, {passive: false});
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) molStop(); else if (mol.atoms.length) molStart();
  });
  if (window.ResizeObserver) { new ResizeObserver(() => molResize()).observe(molCanvas); }
  else { window.addEventListener('resize', molResize); }
  if (hToggle) {
    hToggle.addEventListener('click', () => {
      mol.showH = !mol.showH;
      mol.hover = -1;
      syncHToggle();
      molFit();
      molDraw();
    });
  }
  syncHToggle();
}

/* ---------------------------------------------------------------- sections */
const SECTIONS = ['screen', 'result', 'evidence', 'why'];
function setSection(name) {
  if (!SECTIONS.includes(name)) return;
  SECTIONS.forEach((key) => {
    const panel = document.getElementById('panel-' + key);
    const tab = document.getElementById('tab-' + key);
    const on = key === name;
    if (panel) panel.classList.toggle('is-active', on);
    if (tab) {
      tab.setAttribute('aria-selected', on ? 'true' : 'false');
      tab.tabIndex = on ? 0 : -1;
    }
  });
  if (name === 'result' && mol.atoms.length) { molResize(); molStart(); } else { molStop(); }
}

SECTIONS.forEach((key, index) => {
  const tab = document.getElementById('tab-' + key);
  if (!tab) return;
  tab.addEventListener('click', () => setSection(key));
  tab.addEventListener('keydown', (event) => {
    let next = null;
    if (event.key === 'ArrowRight') next = (index + 1) % SECTIONS.length;
    else if (event.key === 'ArrowLeft') next = (index - 1 + SECTIONS.length) % SECTIONS.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = SECTIONS.length - 1;
    if (next === null) return;
    event.preventDefault();
    setSection(SECTIONS[next]);
    const target = document.getElementById('tab-' + SECTIONS[next]);
    if (target) target.focus();
  });
});

async function runScore(options) {
  const navigate = !!(options && options.navigate);
  const smiles = smilesEl.value.trim();
  if (navigate) setSection('result');
  if (!smiles) {
    result.innerHTML = `<div class="error-box"><strong>Enter a SMILES string.</strong>Pick an example on the left, or paste a structure such as <code>CC(=O)Oc1ccccc1C(=O)O</code>.</div>`;
    if (!navigate) smilesEl.focus();
    return;
  }
  btn.disabled = true;
  btn.firstElementChild.textContent = 'Scoring…';
  result.classList.add('loading');
  loadStructure(smiles);
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({smiles, name: nameEl.value.trim()}),
    });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || 'Scoring failed');
    renderResult(data);
  } catch (error) {
    result.innerHTML = `<div class="error-box"><strong>Scoring failed.</strong>${esc(error.message)}<div class="hint" style="margin-top:8px">Check that the demo server is still running in the terminal.</div></div>`;
  } finally {
    btn.disabled = false;
    btn.firstElementChild.textContent = 'Run model';
    result.classList.remove('loading');
  }
}

function renderBenchmarks() {
  const tbody = document.querySelector('#bench-table tbody');
  if (!tbody) return;
  tbody.innerHTML = benchmarks.map((row) => {
    let metric;
    if (row.task === 'binary') {
      metric = `AP ${fmt(row.test_ap, 2)} · ROC ${fmt(row.test_roc_auc, 2)} · BA ${fmt(row.test_balanced_accuracy, 2)}`;
    } else {
      metric = `R² ${fmt(row.test_r2, 2)} · RMSE ${fmt(row.test_rmse, 2)} · r ${fmt(row.test_pearson, 2)}`;
    }
    return `<tr><td><strong>${esc(row.label)}</strong></td><td>${esc(row.model)}</td><td class="num">${metric}</td><td class="num">${row.test_n ?? '—'}</td></tr>`;
  }).join('');
}

async function boot() {
  try {
    const [examplesResponse, benchmarksResponse] = await Promise.all([
      fetch('/api/examples'), fetch('/api/benchmarks')
    ]);
    const examplesData = await examplesResponse.json();
    const benchmarksData = await benchmarksResponse.json();
    examples = examplesData.examples || [];
    benchmarks = benchmarksData.benchmarks || [];
    renderExamples();
    renderBenchmarks();
    const preferred = examples.find((item) => item.name === 'genistein') || examples[0];
    if (preferred) {
      smilesEl.value = preferred.smiles;
      nameEl.value = preferred.name;
      activeExample = preferred.name;
      const chip = [...examplesEl.querySelectorAll('.chip')].find((item) => item.textContent === preferred.name.replaceAll('_', ' '));
      if (chip) chip.classList.add('active');
      runScore();
    }
  } catch (error) {
    console.error(error);
  }
}

form.addEventListener('submit', (event) => { event.preventDefault(); runScore({navigate: true}); });
document.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') runScore({navigate: true});
});
boot();
</script>
</body>
</html>
"""


def make_handler(scorer: DemoScorer):
    class DemoHandler(BaseHTTPRequestHandler):
        server_version = "EVSELDemo/1.0"

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(
                status,
                json.dumps(_json_safe(payload)).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _path(self) -> str:
            return urlparse(self.path).path

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            path = self._path()
            if path == "/":
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/examples":
                self._json(200, {"examples": scorer.examples})
                return
            if path == "/api/benchmarks":
                self._json(200, {"benchmarks": scorer.benchmarks})
                return
            if path == "/api/health":
                self._json(
                    200,
                    {
                        "ok": True,
                        "endpoints": len(ENDPOINT_META),
                        "models_loaded": True,
                        "examples": len(scorer.examples),
                        "disclaimer": DISCLAIMER,
                    },
                )
                return
            self._json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            route = self._path()
            if route not in {"/api/predict", "/api/structure"}:
                self._json(404, {"ok": False, "error": "Not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > 20_000:
                self._json(413, {"ok": False, "error": "Request too large"})
                return
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json(400, {"ok": False, "error": "Invalid JSON"})
                return
            smiles = str(payload.get("smiles", "")).strip()
            name = str(payload.get("name", "")).strip()[:120]
            if not smiles:
                self._json(400, {"ok": False, "error": "SMILES is required"})
                return

            if route == "/api/structure":
                # Display geometry only. Deliberately separate from scoring:
                # it cannot reach fusion.score_frame and cannot alter a result.
                try:
                    self._json(200, _structure_payload(smiles))
                except Exception as exc:  # pragma: no cover - defensive
                    self._json(
                        200,
                        {
                            "ok": False,
                            "valid": False,
                            "atoms": [],
                            "bonds": [],
                            "fallback_svg": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                    )
                return

            try:
                scored = scorer.score(name, smiles)
            except Exception as exc:  # pragma: no cover - defensive for live demo
                self._json(
                    500,
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                )
                return
            self._json(200, scored)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            print(f"[demo] {self.address_string()} {format % args}")

    return DemoHandler


def serve(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    scorer = DemoScorer(
        data_dir,
        Path(args.model_dir),
        Path(args.module_model_dir),
        results_dir,
        _find_regulatory(args.regulatory),
    )
    if not scorer.examples:
        print("WARNING: examples/example_input.csv not found; use a custom SMILES.")

    handler = make_handler(scorer)
    try:
        httpd = ThreadingHTTPServer((args.host, args.port), handler)
    except OSError as exc:
        raise SystemExit(
            f"Could not start on {args.host}:{args.port}: {exc}\n"
            f"Try another port: teratogen-screen demo --port {args.port + 1}"
        ) from exc
    httpd.daemon_threads = True

    url = f"http://{args.host}:{args.port}"
    print("\nEVSEL live screening demo")
    print(f"  URL:    {url}")
    print(f"  Models: {Path(args.model_dir)} + {Path(args.module_model_dir)}")
    print(f"  Data:   {data_dir}")
    print("  Press Ctrl+C to stop.\n")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo.")
    finally:
        httpd.server_close()
    return 0


def add_demo_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "demo",
        help="Launch the local interactive screening demo",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-dir", default=CORE_MODEL_DIR)
    parser.add_argument("--module-model-dir", default=MODULE_MODEL_DIR)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument(
        "--regulatory",
        default=None,
        help="Optional regulatory_context.csv path; auto-detected when omitted",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser window automatically",
    )
    parser.set_defaults(func=serve)


if __name__ == "__main__":
    raise SystemExit("Run with: teratogen-screen demo")
