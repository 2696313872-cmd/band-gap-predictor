import json
import os
import pickle
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.conversions import StructureToComposition
from matminer.featurizers.base import MultipleFeaturizer

# ── i18n ──────────────────────────────────────────────────────────────────────
TEXT = {
    "zh": {
        "title":          "Band Gap 在线预测",
        "subtitle":       "输入 mp-id（例如 mp-9900）或元素符号（如 Si 或 Si, O）搜索结构并预测带隙。",
        "language":       "语言 / Language",
        "input_label":    "输入 mp-id 或元素（例如：mp-9900 / Si / Si, O）",
        "predict":        "预测",
        "files_ok":       "文件齐全。",
        "files_missing":  "缺少文件：",
        "not_found":      "找不到该 mp-id 的结构，请检查输入。",
        "no_elem_match":  "未找到含这些元素的结构。",
        "found_one":      "找到 1 个匹配结构",
        "found_many":     "找到 {n} 个匹配结构，请选择：",
        "select_label":   "选择结构",
        "material_info":  "材料信息",
        "formula":        "化学式",
        "crystal_system": "晶系",
        "space_group":    "空间群",
        "pred_result":    "预测结果",
        "non_metal_prob": "非金属概率",
        "pred_gap":       "预测 Band Gap",
        "material_type":  "材料类型",
        "metal":          "🔴 金属",
        "semiconductor":  "🟢 半导体 / 绝缘体",
        "note":           "两步法：先分类（金属/非金属），再对非金属回归带隙。金属输出 0 eV。",
        "debug":          "调试信息",
        "predicting":     "计算中，请稍候…",
    },
    "en": {
        "title":          "Online Band Gap Predictor",
        "subtitle":       "Enter an mp-id (e.g., mp-9900) or element symbols (e.g., Si or Si, O) to predict band gap.",
        "language":       "Language / 语言",
        "input_label":    "Enter mp-id or elements (e.g., mp-9900 / Si / Si, O)",
        "predict":        "Predict",
        "files_ok":       "All required files are present.",
        "files_missing":  "Missing files:",
        "not_found":      "Cannot find the structure for this mp-id. Please check your input.",
        "no_elem_match":  "No structures found with these elements.",
        "found_one":      "Found 1 matching structure",
        "found_many":     "Found {n} matching structures, please select:",
        "select_label":   "Select structure",
        "material_info":  "Material Info",
        "formula":        "Formula",
        "crystal_system": "Crystal System",
        "space_group":    "Space Group",
        "pred_result":    "Prediction Result",
        "non_metal_prob": "Non-metal Probability",
        "pred_gap":       "Predicted Band Gap",
        "material_type":  "Material Type",
        "metal":          "🔴 Metal",
        "semiconductor":  "🟢 Semiconductor / Insulator",
        "note":           "Two-step model: (1) classify metal/non-metal, (2) regress band gap for non-metals. Output 0 eV for metals.",
        "debug":          "Debug Info",
        "predicting":     "Computing, please wait…",
    },
}

REQUIRED_FILES = [
    "classifier.pkl", "regressor.pkl", "imputer.pkl",
    "feature_columns.json", "mp_structures.pkl",
]


# ── Asset Loading ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_assets():
    classifier  = joblib.load("classifier.pkl")
    regressor   = joblib.load("regressor.pkl")
    imputer     = joblib.load("imputer.pkl")

    # ── Fix sklearn version incompatibility ──────────────────────────────────
    if not hasattr(imputer, "_fill_dtype"):
        imputer._fill_dtype = np.float64

    with open("feature_columns.json", "r", encoding="utf-8") as f:
        feature_columns = json.load(f)
    with open("mp_structures.pkl", "rb") as f:
        id_to_structure = pickle.load(f)

    ep_featurizer     = ElementProperty.from_preset("magpie")
    struct_featurizer = MultipleFeaturizer([DensityFeatures(), GlobalSymmetryFeatures()])

    return (classifier, regressor, imputer, feature_columns,
            id_to_structure, ep_featurizer, struct_featurizer)


# ── Helpers ────────────────────────────────────────────────────────────────────
def get_crystal_info(structure):
    """从 pymatgen Structure 提取晶体学信息。"""
    try:
        analyzer = SpacegroupAnalyzer(structure)
        return {
            "formula":        structure.composition.reduced_formula,
            "crystal_system": analyzer.get_crystal_system().capitalize(),
            "space_group":    f"{analyzer.get_space_group_symbol()} (#{analyzer.get_space_group_number()})",
        }
    except Exception:
        return {
            "formula":        structure.composition.reduced_formula,
            "crystal_system": "Unknown",
            "space_group":    "Unknown",
        }


def search_by_elements(query, id_to_structure):
    """返回结构中包含所有查询元素的 mp-id 列表（最多 100 条）。"""
    elements = {e.strip().capitalize()
                for e in query.replace(",", " ").split() if e.strip()}
    if not elements:
        return []
    results = []
    for mpid, struct in id_to_structure.items():
        struct_elems = {str(el) for el in struct.composition.elements}
        if elements.issubset(struct_elems):
            results.append(mpid)
    return sorted(results)[:100]


def make_option_label(mpid, id_to_structure):
    """生成下拉选项的显示文字：mp-id | 化学式 | 原子数。"""
    try:
        struct  = id_to_structure[mpid]
        formula = struct.composition.reduced_formula
        n_atoms = len(struct)
        return f"{mpid}  |  {formula}  ({n_atoms} atoms)"
    except Exception:
        return mpid


def featurize_structure(structure, ep_featurizer, struct_featurizer):
    df = pd.DataFrame({"structure": [structure]})
    df = StructureToComposition().featurize_dataframe(df, "structure")
    df = ep_featurizer.featurize_dataframe(df, col_id="composition", ignore_errors=True)
    df = struct_featurizer.featurize_dataframe(df, col_id="structure", ignore_errors=True)
    feature_labels = ep_featurizer.feature_labels() + struct_featurizer.feature_labels()
    return pd.get_dummies(df[feature_labels])


def align_columns(X, feature_columns):
    X_aligned = X.copy()
    for col in feature_columns:
        if col not in X_aligned.columns:
            X_aligned[col] = 0.0
    return X_aligned[feature_columns]


def run_prediction(structure, classifier, regressor, imputer,
                   feature_columns, ep_featurizer, struct_featurizer):
    X_raw     = featurize_structure(structure, ep_featurizer, struct_featurizer)
    X_aligned = align_columns(X_raw, feature_columns)
    X_imp     = imputer.transform(X_aligned)
    X_final   = pd.DataFrame(X_imp, columns=feature_columns)

    if hasattr(classifier, "predict_proba"):
        proba_non_metal = float(classifier.predict_proba(X_final)[0, 1])
    else:
        proba_non_metal = float(classifier.predict(X_final)[0])

    is_non_metal = int(proba_non_metal >= 0.5)
    gap_value    = max(float(regressor.predict(X_final)[0]), 0.0)
    y_pred       = gap_value * is_non_metal

    return proba_non_metal, is_non_metal, y_pred, X_raw, X_aligned, X_final


# ── Main App ───────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(page_title="Band Gap Predictor", layout="centered")

    lang = st.sidebar.selectbox("语言 / Language", ["zh", "en"], index=0)
    t    = TEXT[lang]

    st.title(t["title"])
    st.write(t["subtitle"])

    # ── File check ────────────────────────────────────────────────────────────
    missing = [f for f in REQUIRED_FILES if not os.path.exists(f)]
    if missing:
        st.error(t["files_missing"] + " " + ", ".join(missing))
        st.stop()
    else:
        st.success(t["files_ok"])

    (classifier, regressor, imputer, feature_columns,
     id_to_structure, ep_featurizer, struct_featurizer) = load_assets()

    # ── Input & element search ────────────────────────────────────────────────
    query = st.text_input(t["input_label"], value="mp-9900").strip()

    selected_mpid = None

    if query.lower().startswith("mp-"):
        # ── Direct mp-id ──────────────────────────────────────────────────────
        selected_mpid = query

    elif query:
        # ── Element search ────────────────────────────────────────────────────
        matched = search_by_elements(query, id_to_structure)

        if not matched:
            st.warning(t["no_elem_match"])

        elif len(matched) == 1:
            selected_mpid = matched[0]
            st.info(f"✅ {t['found_one']}：**{selected_mpid}**")

        else:
            st.info(t["found_many"].format(n=len(matched)))
            labels  = [make_option_label(m, id_to_structure) for m in matched]
            chosen  = st.selectbox(t["select_label"], labels)
            selected_mpid = matched[labels.index(chosen)]

    # ── Predict button ────────────────────────────────────────────────────────
    if st.button(t["predict"], type="primary"):

        if not selected_mpid or selected_mpid not in id_to_structure:
            st.error(t["not_found"])
            st.stop()

        structure    = id_to_structure[selected_mpid]
        crystal_info = get_crystal_info(structure)

        # Material info card
        st.subheader(t["material_info"])
        c1, c2, c3 = st.columns(3)
        c1.metric(t["formula"],        crystal_info["formula"])
        c2.metric(t["crystal_system"], crystal_info["crystal_system"])
        c3.metric(t["space_group"],    crystal_info["space_group"])

        st.divider()

        # Prediction
        with st.spinner(t["predicting"]):
            (proba_non_metal, is_non_metal, y_pred,
             X_raw, X_aligned, X_final) = run_prediction(
                structure, classifier, regressor, imputer,
                feature_columns, ep_featurizer, struct_featurizer,
            )

        st.subheader(t["pred_result"])
        c1, c2 = st.columns(2)
        c1.metric(t["non_metal_prob"], f"{proba_non_metal:.3f}")
        c2.metric(t["pred_gap"],       f"{y_pred:.4f} eV")

        mat_type = t["semiconductor"] if is_non_metal else t["metal"]
        st.write(f"**{t['material_type']}：** {mat_type}")

        st.caption(t["note"])

        with st.expander(t["debug"]):
            st.write("mp-id :", selected_mpid)
            st.write("X_raw shape     :", X_raw.shape)
            st.write("X_aligned shape :", X_aligned.shape)
            st.write("X_final shape   :", X_final.shape)


if __name__ == "__main__":
    main()
