"""Shared helpers for the scalar-baseline and acquisition analyses.

Reads the raw FemtoTools CSM exports of maps A-E (Data/Map-<m>/*_N.txt, test N 0-based),
the instrument Results file, the training labels and the per-indent table of the evaluation
map (Data/Map-E_per_indent_SEM_registration.csv). All paths are relative to the repository root.
"""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data"
OUT = ROOT / "Outputs" / "Validation" / "05_scalar_baselines_and_acquisition"
MAPS = "ABCDE"
RESULTS_FILE = DATA / "Results_2025-03-11,13h03m03s.txt"
REGISTRATION_FILE = DATA / "Map-E_per_indent_SEM_registration.csv"
LABELS_FILE = DATA / "training_labels.xlsx"

# Elastic constants used to convert the reduced modulus to the sample modulus
# (diamond tip E_i = 1140 GPa, nu_i = 0.07; sample nu = 0.3).
E_TIP_GPA, NU_TIP, NU_SAMPLE = 1140.0, 0.07, 0.3

PHASE_LOADING = 2      # CSM loading segment
HC_MIN_DEPTH_AVG_NM = 40.0  # lower bound of the depth-averaged hardness and modulus


def map_files(m):
    """Raw files of map m sorted by test number; returns list of (test, path)."""
    files = [(int(re.search(r"_(\d+)\.txt$", p.name).group(1)), p) for p in (DATA / f"Map-{m}").glob("*.txt")]
    return sorted(files)


def read_raw(path):
    """Read one raw CSM file. Row 3 holds the column names and row 4 the units."""
    with open(path, encoding="latin1") as f:
        head = [next(f) for _ in range(4)]
    stem = head[1].strip()
    names = head[2].rstrip("\n").split("\t")
    df = pd.read_csv(path, sep="\t", skiprows=4, header=None, names=names, encoding="latin1",
                     engine="c", na_values=["NaN"])
    return df, stem


def loading_segment(df):
    return df[df["Phase"] == PHASE_LOADING]


def depth_averaged(df):
    """Mean CSM hardness [GPa] and reduced modulus [GPa] over the loading segment from
    40 nm contact depth to peak load."""
    L = loading_segment(df)
    k = L["Contact Depth"].to_numpy(float) * 1000 >= HC_MIN_DEPTH_AVG_NM
    return (float(np.nanmean(L["Hardness"].to_numpy(float)[k]) / 1000),
            float(np.nanmean(L["Reduced Mod."].to_numpy(float)[k]) / 1000))


def sample_modulus(er_gpa):
    """Sample modulus E [GPa] from the reduced modulus E_r [GPa]."""
    er_gpa = np.asarray(er_gpa, float)
    return (1 - NU_SAMPLE ** 2) / (1 / er_gpa - (1 - NU_TIP ** 2) / E_TIP_GPA)


def results_table():
    """Instrument Results file with array index and test number parsed from the identifier."""
    R = pd.read_csv(RESULTS_FILE, sep="\t")
    R["array"] = R["Identifier/Index"].str.extract(r",\s*(\d+)/")[0].astype(int)
    R["test"] = R["Identifier/Index"].str.extract(r"/(\d+)$")[0].astype(int)
    return R


def map_array_index(m):
    """Array index of map m in the Results file, taken from the stem of its raw files."""
    _, p = map_files(m)[0]
    return int(re.search(r"_(\d+)_\d+\.txt$", p.name).group(1))


def instrument_scalars():
    """Depth-averaged H and E [GPa] reported by the instrument for every indent of maps A-E."""
    R = results_table()
    rows = []
    for m in MAPS:
        r = R[R.array == map_array_index(m)][["test", "Hardness [MPa]", "Reduced Mod. [MPa]"]].copy()
        r["map"] = m
        rows.append(r)
    A = pd.concat(rows, ignore_index=True)
    A["H_GPa"] = A["Hardness [MPa]"] / 1000
    A["Er_GPa"] = A["Reduced Mod. [MPa]"] / 1000
    A["E_GPa"] = sample_modulus(A["Er_GPa"])
    return A[["map", "test", "H_GPa", "Er_GPa", "E_GPa"]]


def labelled_set():
    """Training labels (1078 curves of maps A-D) joined with the instrument H and E."""
    L = pd.read_excel(LABELS_FILE)
    L["map"] = L.test_name.astype(str).str.strip().str.extract(r"Map-(\w)_")[0]
    L["test"] = L.test_name.astype(str).str.strip().str.extract(r"Test(\d+)")[0].astype(int)
    return L.merge(instrument_scalars(), on=["map", "test"], how="left")


def registration():
    return pd.read_csv(REGISTRATION_FILE)


def sorted_labels(lab, values):
    """Relabel clusters 0..k-1 in order of increasing mean of `values`."""
    lab = np.asarray(lab)
    u = np.unique(lab)
    order = np.argsort(np.argsort([values[lab == i].mean() for i in u]))
    return order[np.searchsorted(u, lab)]


def write_json(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    return p
