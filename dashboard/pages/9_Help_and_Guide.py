"""
Help and guide for experiment workspaces.
"""

import sys
from pathlib import Path

PAGES_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PAGES_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="Help and Guide - OSR Dashboard", layout="wide", initial_sidebar_state="expanded")
st.session_state["_dashboard_last_page_id"] = "help"

st.title("Help and Guide")
st.caption("What each workspace is for, and what questions it should answer.")

st.markdown("### Main Experiments")
st.markdown("- Goal: compare high-level strategies for OSR: no augmentation, positive augmentation, negative augmentation, and SSL.")
st.markdown("- Typical questions: do these strategies help at all, and if more than one helps, do the gains stack when combined?")
st.markdown("- Recommendation: keep only strong representative methods here so this workspace stays clean and decision-oriented.")

st.markdown("### HP Ablation")
st.markdown("- Goal: isolate hyperparameter effects while keeping the same core method choices as Main Experiments.")
st.markdown("- Typical questions: which training hyperparameters are robust across datasets and pools, and which ones are sensitive?")
st.markdown("- Recommendation: start from Main Experiments defaults, then change one hyperparameter group at a time for clean comparisons.")

st.markdown("### Neg Ablation")
st.markdown("- Goal: analyze which negative generation types are useful and which integration style works best.")
st.markdown("- Typical questions: which negative variants improve unknown rejection most, and are some only useful with/without positive augmentation?")
st.markdown("- Integration modes to ablate in this workspace:")
st.markdown("`kplus1`: one shared unknown head (classic k+1 setup).")
st.markdown("`k`: k-head energy style (no explicit unknown head).")
st.markdown("`kk`: k positive heads + k class-specific negative heads.")
st.markdown("`contrastive`: k heads + contrastive repulsion between each sample and its generated negative.")
st.markdown("- Recommendation: run broader method grids here and use this workspace to pick your best negative method.")

st.markdown("### SSL Ablation")
st.markdown("- Goal: study whether SSL pretraining helps OSR and which SSL setup helps most.")
st.markdown("- Typical questions: does SSL improve known/unknown balance, and which SSL pretraining choices transfer best?")
st.markdown("- Recommendation: isolate SSL-specific knobs here so comparisons stay fair and easier to interpret.")

st.markdown("### Workflow")
st.markdown("- Use **Configuration** to create sweeps for the two hybrid datasets: CIFAR10 -> CIFAR100 and MNIST -> EMNIST letters.")
st.markdown("- Use **Results (Large)** and **Model Bank** with the same workspace selection for consistent analysis.")
st.markdown("- Keep exploratory or one-off runs out of core workspaces unless they serve a specific ablation question.")

st.markdown("### CIFAR10 -> CIFAR100 Pool Presets")
st.markdown(
    """
| Pool | Included classes |
| --- | --- |
| `A` | airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck |
| `B` | bird, cat, deer, dog, frog, horse |
| `C` | airplane, automobile, ship, truck |
| `D` | automobile, dog, truck |
| `E` | airplane, automobile, dog |
| `F` | cat, dog, truck |
| `G` | deer, horse, truck |
| `H` | cat, dog |
| `I` | deer, horse |
| `J` | dog, airplane |
| `K` | frog, ship |
| `L` | automobile, truck |
| `M` | automobile, airplane |
"""
)

st.markdown("### MNIST -> EMNIST Letters Pool Presets")
st.markdown(
    """
| Pool | Role | Included digit classes |
| --- | --- | --- |
| `A` | Full pool | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 |
| `B` | Large morphology pool | loop/curved digits: 0, 3, 6, 8, 9 |
| `C` | Large morphology pool | open/angular digits: 1, 2, 4, 5, 7 |
| `D` | Pair baseline | 3, 8 |
| `E` | Add intervention | 3, 8, 9 |
| `F` | Pair baseline | 1, 7 |
| `G` | Add intervention | 1, 4, 7 |
| `H` | Pair baseline | 0, 6 |
| `I` | Swap intervention | 0, 9 |
| `J` | Trio baseline | 1, 4, 7 |
| `K` | Swap intervention | 1, 2, 4 |
"""
)
st.markdown("- MNIST training uses digit classes only. Test data includes MNIST digit test samples as known candidates and EMNIST letters as unknown classes.")
st.markdown("- Pool criteria: full coverage, two broad digit-morphology groups, then additions/swaps around visually confusable digit pairs.")
