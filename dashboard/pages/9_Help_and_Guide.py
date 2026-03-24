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
from experiments.known_layouts import describe_known_classes, iter_grouped_known_layouts

st.set_page_config(page_title="Help and Guide — OSR Dashboard", layout="wide", initial_sidebar_state="expanded")

st.title("Help and Guide")
st.caption("What each workspace is for, and what questions it should answer.")

st.markdown("### Main")
st.markdown(
    "- Goal: compare high-level strategies for OSR: no augmentation, positive augmentation, negative augmentation, and SSL."
)
st.markdown(
    "- Typical questions: do these strategies help at all, and if more than one helps, do the gains stack when combined?"
)
st.markdown(
    "- Recommendation: keep only strong representative methods here so this workspace stays clean and decision-oriented."
)

st.markdown("### HP Ablation")
st.markdown(
    "- Goal: isolate hyperparameter effects while keeping the same core method choices as Main."
)
st.markdown(
    "- Typical questions: which training hyperparameters are robust across datasets and known-set sizes, and which ones are sensitive?"
)
st.markdown(
    "- Recommendation: start from Main defaults, then change one hyperparameter group at a time for clean comparisons."
)

st.markdown("### Neg Ablation")
st.markdown(
    "- Goal: analyze which negative generation types are useful and which integration style works best."
)
st.markdown(
    "- Typical questions: which negative variants improve unknown rejection most, and are some only useful with/without positive augmentation?"
)
st.markdown("- Integration modes to ablate in this workspace:")
st.markdown("`kplus1`: one shared unknown head (classic k+1 setup).")
st.markdown("`k`: k-head energy style (no explicit unknown head).")
st.markdown("`kk`: k positive heads + k class-specific negative heads.")
st.markdown("`contrastive`: k heads + contrastive repulsion between each sample and its generated negative.")
st.markdown(
    "- Recommendation: run broader method grids here (e.g., `n_*` and `b_*`) and use this workspace to pick your best negative method."
)

st.markdown("### SSL Ablation")
st.markdown(
    "- Goal: study whether SSL pretraining helps OSR and which SSL setup helps most."
)
st.markdown(
    "- Typical questions: does SSL improve known/unknown balance, and which SSL pretraining choices transfer best?"
)
st.markdown(
    "- Recommendation: isolate SSL-specific knobs here so comparisons stay fair and easier to interpret."
)

st.markdown("### Workflow")
st.markdown("- Use **Configuration** to pick one workspace at a time and create sweeps.")
st.markdown("- Use **Results Analytic** and **Latent Analytics** with the same workspace selection for consistent analysis.")
st.markdown("- Keep exploratory or one-off runs out of core workspaces unless they serve a specific ablation question.")

st.markdown("### Grouped Known/Unknown Layouts")
st.markdown("- Grouped datasets save under `dataset/<count>_known/<variant1|variant2>/Known_<classes>/...`.")
st.markdown("- The exact class list is still kept in the trailing `Known_<classes>` folder for compatibility.")

for dataset in ("mnist", "fashion-mnist", "cifar10"):
    st.markdown(f"#### {dataset}")
    if dataset == "fashion-mnist":
        st.markdown("- Current Fashion-MNIST entries are placeholders and can be changed in `experiments/known_layouts.py`.")
    for count_folder, variant, classes in iter_grouped_known_layouts(dataset):
        class_desc = describe_known_classes(dataset, classes)
        st.markdown(f"- `{count_folder} / {variant}`: Known `{{{class_desc}}}`")
