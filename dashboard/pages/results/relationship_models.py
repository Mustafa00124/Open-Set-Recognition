"""Results page diversity relationship modeling."""

from dashboard.pages.results import config as _config
globals().update(vars(_config))

import math

import numpy as np


def bind_context(ctx):
    globals().update(ctx)


_RELATIONSHIP_ID_COLS = {"Pool", "Pool variant", "Method", "Model", "Seed"}
_RELATIONSHIP_TARGET_COLS = {"AUROC", "CSA"}


def _relationship_numeric_cols(data):
    cols = []
    for col in data.columns:
        if col in _RELATIONSHIP_ID_COLS or col in _RELATIONSHIP_TARGET_COLS:
            continue
        numeric = pd.to_numeric(data[col], errors="coerce")
        if numeric.notna().sum() >= 3 and numeric.nunique(dropna=True) >= 2:
            cols.append(col)
    return cols


def _relationship_dataset(df, target, key_prefix):
    model_key, inter_metric, intra_metric, within_metric = _render_diversity_metric_controls(key_prefix)
    corr_table, data = _config_diversity_correlation_df(
        df,
        target,
        model_key=model_key,
        inter_metric=inter_metric,
        intra_metric=intra_metric,
        within_metric=within_metric,
    )
    return corr_table, data


def _feature_frame(data, feature_cols, *, include_csa):
    cols = list(feature_cols) + (["CSA"] if include_csa else []) + ["AUROC"]
    work = data[cols + [c for c in ["Pool", "Method", "Model", "Seed"] if c in data.columns]].copy()
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=cols)
    return work


def _regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {"Rows": 0, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan}
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (np.sum(err * err) / denom)) if denom > 0 else np.nan
    return {"Rows": int(len(y_true)), "MAE": mae, "RMSE": rmse, "R2": r2}


def _format_metric_table(rows):
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col in ["MAE", "RMSE", "R2"]:
        if col in out.columns:
            out[col] = out[col].map(lambda v: "-" if v is None or pd.isna(v) else f"{float(v):.3f}")
    return out


def _holdout_mask(work):
    n = len(work)
    if n < 8:
        return np.zeros(n, dtype=bool)
    if "Pool" in work.columns and work["Pool"].nunique(dropna=True) >= 4:
        pools = sorted(work["Pool"].dropna().astype(str).unique().tolist())
        test_pools = set(pools[:: max(2, math.ceil(len(pools) / 3))])
        mask = work["Pool"].astype(str).isin(test_pools).to_numpy()
        if 0 < mask.sum() < n:
            return mask
    rng = np.random.default_rng(0)
    idx = np.arange(n)
    rng.shuffle(idx)
    mask = np.zeros(n, dtype=bool)
    mask[idx[: max(1, int(round(n * 0.25)))]] = True
    return mask


def _standardize_train_test(x_train, x_test):
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    return (x_train - mean) / std, (x_test - mean) / std, mean, std


def _plot_predicted_actual(pred_df, title):
    try:
        import plotly.express as px
    except ImportError:
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
        return
    fig = px.scatter(
        pred_df,
        x="Actual AUROC",
        y="Predicted AUROC",
        color="Split" if "Split" in pred_df.columns else None,
        hover_data=[c for c in ["Pool", "Method", "Model", "Seed"] if c in pred_df.columns],
        title=title,
    )
    lo = float(np.nanmin(pred_df[["Actual AUROC", "Predicted AUROC"]].to_numpy()))
    hi = float(np.nanmax(pred_df[["Actual AUROC", "Predicted AUROC"]].to_numpy()))
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="gray", dash="dash"))
    st.plotly_chart(fig, use_container_width=True)


def _plot_residuals(pred_df, title):
    try:
        import plotly.express as px
    except ImportError:
        return
    plot_df = pred_df.copy()
    plot_df["Residual"] = plot_df["Predicted AUROC"] - plot_df["Actual AUROC"]
    x_col = "Pool" if "Pool" in plot_df.columns else "Actual AUROC"
    fig = px.scatter(
        plot_df,
        x=x_col,
        y="Residual",
        color="Split" if "Split" in plot_df.columns else None,
        hover_data=[c for c in ["Method", "Model", "Seed"] if c in plot_df.columns],
        title=title,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)


def _neural_fit(work, feature_cols, *, hidden_width, epochs, lr, weight_decay):
    import torch

    x = work[feature_cols].to_numpy(dtype=np.float32)
    y = work["AUROC"].to_numpy(dtype=np.float32)
    test_mask = _holdout_mask(work)
    train_mask = ~test_mask
    if train_mask.sum() < 3:
        train_mask[:] = True
        test_mask[:] = False

    x_train = x[train_mask]
    x_test = x[test_mask]
    x_train_s, x_test_s, x_mean, x_std = _standardize_train_test(x_train, x_test if len(x_test) else x_train)
    y_mean = float(y[train_mask].mean())
    y_std = float(y[train_mask].std() or 1.0)
    y_train_s = (y[train_mask] - y_mean) / y_std

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(len(feature_cols), int(hidden_width)),
        torch.nn.ReLU(),
        torch.nn.Linear(int(hidden_width), 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    xt = torch.tensor(x_train_s, dtype=torch.float32)
    yt = torch.tensor(y_train_s.reshape(-1, 1), dtype=torch.float32)
    for _ in range(int(epochs)):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(xt), yt)
        loss.backward()
        opt.step()

    x_all_s = (x - x_mean) / x_std
    with torch.no_grad():
        pred = model(torch.tensor(x_all_s, dtype=torch.float32)).numpy().reshape(-1) * y_std + y_mean

    pred_df = work[[c for c in ["Pool", "Method", "Model", "Seed"] if c in work.columns]].copy()
    pred_df["Actual AUROC"] = y
    pred_df["Predicted AUROC"] = pred
    pred_df["Split"] = np.where(test_mask, "Holdout", "Train")

    rows = []
    rows.append({"Split": "Train", **_regression_metrics(y[train_mask], pred[train_mask])})
    if test_mask.any():
        rows.append({"Split": "Holdout", **_regression_metrics(y[test_mask], pred[test_mask])})

    return {
        "kind": "neural",
        "model": model,
        "feature_cols": list(feature_cols),
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "metrics": rows,
        "predictions": pred_df,
    }


def _pysr_fit(work, feature_cols, *, niterations, timeout_seconds, maxsize):
    from pysr import PySRRegressor

    x = work[feature_cols].to_numpy(dtype=np.float32)
    y = work["AUROC"].to_numpy(dtype=np.float32)
    test_mask = _holdout_mask(work)
    train_mask = ~test_mask
    if train_mask.sum() < 3:
        train_mask[:] = True
        test_mask[:] = False

    x_train_s, _x_test_s, x_mean, x_std = _standardize_train_test(x[train_mask], x[test_mask] if test_mask.any() else x[train_mask])
    x_all_s = (x - x_mean) / x_std
    out_dir = LARGE_POOL_INSIGHT_CACHE_ROOT / "pysr"
    out_dir.mkdir(parents=True, exist_ok=True)
    variable_names = [f"x{i}" for i in range(len(feature_cols))]
    model = PySRRegressor(
        niterations=int(niterations),
        timeout_in_seconds=int(timeout_seconds),
        maxsize=int(maxsize),
        model_selection="best",
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["square", "sqrt", "log1p", "abs"],
        variable_names=variable_names,
        output_directory=str(out_dir),
        random_state=0,
        deterministic=True,
        parallelism="serial",
        verbosity=0,
    )
    model.fit(x_train_s, y[train_mask])
    pred = np.asarray(model.predict(x_all_s), dtype=float).reshape(-1)

    pred_df = work[[c for c in ["Pool", "Method", "Model", "Seed"] if c in work.columns]].copy()
    pred_df["Actual AUROC"] = y
    pred_df["Predicted AUROC"] = pred
    pred_df["Split"] = np.where(test_mask, "Holdout", "Train")

    rows = [{"Split": "Train", **_regression_metrics(y[train_mask], pred[train_mask])}]
    if test_mask.any():
        rows.append({"Split": "Holdout", **_regression_metrics(y[test_mask], pred[test_mask])})

    equations = getattr(model, "equations_", pd.DataFrame()).copy()
    if not equations.empty:
        for col in equations.columns:
            if equations[col].dtype == object:
                equations[col] = equations[col].map(lambda v: str(v))

    return {
        "kind": "pysr",
        "model": model,
        "feature_cols": list(feature_cols),
        "x_mean": x_mean,
        "x_std": x_std,
        "metrics": rows,
        "predictions": pred_df,
        "equations": equations,
    }


def _render_feature_controls(data, key_prefix):
    feature_options = _relationship_numeric_cols(data)
    default_features = feature_options[:3] if len(feature_options) >= 3 else feature_options
    include_pool_average = st.checkbox(
        "Include known-unknown pool-average diversity",
        value=False,
        key=f"{key_prefix}_include_pool_average",
    )
    shown_options = feature_options if include_pool_average else [c for c in feature_options if "pool-average" not in c.lower()]
    default_features = [c for c in default_features if c in shown_options] or shown_options[: min(3, len(shown_options))]
    selected = st.multiselect(
        "Diversity predictors",
        options=shown_options,
        default=default_features,
        key=f"{key_prefix}_features",
    )
    include_csa = st.checkbox("Add CSA as predictor", value=False, key=f"{key_prefix}_include_csa")
    return selected, include_csa


def _render_correlation_tab(corr_table, data):
    st.markdown("**Diversity/outcome correlation**")
    st.caption("Computed across visible experiment configs. Outcomes are AUROC and CSA levels for each row.")
    if corr_table.empty:
        st.info("Not enough complete config rows to compute diversity/outcome correlations.")
    else:
        st.dataframe(corr_table, use_container_width=True, hide_index=True)

    numeric_cols = _relationship_numeric_cols(data)
    if numeric_cols and "AUROC" in data.columns:
        try:
            import plotly.express as px
        except ImportError:
            px = None
        if px is not None:
            x_col = st.selectbox("Scatter x-axis", options=numeric_cols, key="relationship_corr_x")
            color_col = st.selectbox("Color", options=["Pool", "Method", "Model"], key="relationship_corr_color")
            plot_df = data[[x_col, "AUROC", color_col]].copy()
            plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
            plot_df["AUROC"] = pd.to_numeric(plot_df["AUROC"], errors="coerce")
            plot_df = plot_df.dropna(subset=[x_col, "AUROC"])
            if not plot_df.empty:
                st.plotly_chart(
                    px.scatter(plot_df, x=x_col, y="AUROC", color=color_col, title=f"{x_col} vs AUROC"),
                    use_container_width=True,
                )

    st.markdown("#### Config rows used")
    if data.empty:
        st.info("No config rows matched the current filters.")
    else:
        st.dataframe(data, use_container_width=True, hide_index=True)


def _render_neural_tab(data):
    feature_cols, include_csa = _render_feature_controls(data, "relationship_nn")
    if not feature_cols:
        st.info("Select at least one diversity predictor.")
        return
    model_features = list(feature_cols) + (["CSA"] if include_csa else [])
    work = _feature_frame(data, feature_cols, include_csa=include_csa)
    if len(work) < 6:
        st.info("Need at least 6 complete rows for the neural fit.")
        return

    c1, c2, c3, c4 = st.columns(4)
    hidden_width = c1.slider("Hidden units", 2, 64, 8, key="relationship_nn_hidden")
    epochs = c2.slider("Epochs", 100, 3000, 800, step=100, key="relationship_nn_epochs")
    lr = c3.number_input("Learning rate", min_value=0.0001, max_value=1.0, value=0.02, step=0.005, format="%.4f", key="relationship_nn_lr")
    weight_decay = c4.number_input("Weight decay", min_value=0.0, max_value=1.0, value=0.001, step=0.001, format="%.4f", key="relationship_nn_wd")

    if st.button("Run neural fit", key="relationship_nn_run"):
        result = _neural_fit(work, model_features, hidden_width=hidden_width, epochs=epochs, lr=lr, weight_decay=weight_decay)
        st.session_state["relationship_last_model"] = result

    result = st.session_state.get("relationship_last_model")
    if not result or result.get("kind") != "neural":
        st.caption("Run the fit to estimate whether a simple one-hidden-layer model can explain AUROC.")
        return
    st.dataframe(_format_metric_table(result["metrics"]), use_container_width=True, hide_index=True)
    _plot_predicted_actual(result["predictions"], "Neural fit: predicted vs actual AUROC")
    _plot_residuals(result["predictions"], "Neural fit residuals")


def _render_pysr_tab(data):
    feature_cols, include_csa = _render_feature_controls(data, "relationship_pysr")
    if not feature_cols:
        st.info("Select at least one diversity predictor.")
        return
    model_features = list(feature_cols) + (["CSA"] if include_csa else [])
    work = _feature_frame(data, feature_cols, include_csa=include_csa)
    if len(work) < 6:
        st.info("Need at least 6 complete rows for symbolic regression.")
        return

    c1, c2, c3 = st.columns(3)
    niterations = c1.slider("Iterations", 5, 200, 40, step=5, key="relationship_pysr_iterations")
    timeout_seconds = c2.slider("Timeout seconds", 10, 600, 90, step=10, key="relationship_pysr_timeout")
    maxsize = c3.slider("Max equation size", 5, 40, 18, key="relationship_pysr_maxsize")

    if st.button("Run symbolic regression", key="relationship_pysr_run"):
        with st.spinner("Running PySR symbolic regression..."):
            result = _pysr_fit(work, model_features, niterations=niterations, timeout_seconds=timeout_seconds, maxsize=maxsize)
        st.session_state["relationship_last_model"] = result

    result = st.session_state.get("relationship_last_model")
    if not result or result.get("kind") != "pysr":
        st.caption("Run PySR to search for compact equations that predict AUROC.")
        return
    st.dataframe(_format_metric_table(result["metrics"]), use_container_width=True, hide_index=True)
    equations = result.get("equations", pd.DataFrame())
    if not equations.empty:
        st.markdown("#### Equation candidates")
        st.dataframe(equations, use_container_width=True, hide_index=True)
    _plot_predicted_actual(result["predictions"], "PySR: predicted vs actual AUROC")
    _plot_residuals(result["predictions"], "PySR residuals")


def _slice_predict(result, grid):
    feature_cols = result["feature_cols"]
    x = grid[feature_cols].to_numpy(dtype=np.float32)
    x_s = (x - result["x_mean"]) / result["x_std"]
    if result["kind"] == "neural":
        import torch

        with torch.no_grad():
            pred = result["model"](torch.tensor(x_s, dtype=torch.float32)).numpy().reshape(-1)
        return pred * result["y_std"] + result["y_mean"]
    return np.asarray(result["model"].predict(x_s), dtype=float).reshape(-1)


def _render_slices_tab(data):
    result = st.session_state.get("relationship_last_model")
    if not result:
        st.info("Run the neural fit or symbolic regression first, then use this tab for slices.")
        return
    feature_cols = result["feature_cols"]
    complete = data.copy()
    for col in feature_cols:
        complete[col] = pd.to_numeric(complete[col], errors="coerce")
    complete = complete.dropna(subset=feature_cols)
    if complete.empty:
        st.info("No complete rows are available for slice defaults.")
        return

    c1, c2 = st.columns(2)
    x_col = c1.selectbox("X variable", options=feature_cols, key="relationship_slice_x")
    color_col = c2.selectbox("Second variable", options=["None"] + [c for c in feature_cols if c != x_col], key="relationship_slice_color")
    base = {col: float(complete[col].median()) for col in feature_cols}
    x_vals = np.linspace(float(complete[x_col].min()), float(complete[x_col].max()), 80)

    rows = []
    if color_col == "None":
        for xv in x_vals:
            item = dict(base)
            item[x_col] = float(xv)
            rows.append(item)
    else:
        q_vals = np.quantile(complete[color_col].to_numpy(dtype=float), [0.1, 0.5, 0.9])
        for qv in q_vals:
            for xv in x_vals:
                item = dict(base)
                item[x_col] = float(xv)
                item[color_col] = float(qv)
                item[f"{color_col} slice"] = f"{qv:.3g}"
                rows.append(item)
    grid = pd.DataFrame(rows)
    grid["Predicted AUROC"] = _slice_predict(result, grid)

    try:
        import plotly.express as px
    except ImportError:
        st.dataframe(grid, use_container_width=True, hide_index=True)
        return
    line_group = f"{color_col} slice" if color_col != "None" else None
    fig = px.line(
        grid,
        x=x_col,
        y="Predicted AUROC",
        color=line_group,
        title=f"{result['kind'].upper()} AUROC slice",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("All non-varied predictors are held at their median complete-row value.")


def _render_relationship_models(df, workspace_key="main_experiments"):
    if "cifar10-100" not in set(df["dataset"].dropna().astype(str)):
        st.info("Diversity relationship modeling is currently available for CIFAR10+100 runs.")
        return
    target_options = _available_target_options(df)
    if len(target_options) <= 1:
        st.info("No `pairwise_auroc_train_all` target-class metrics found in the current filters.")
        return
    target = st.selectbox(
        "AUROC target",
        options=target_options,
        key="relationship_target",
        format_func=lambda t: _target_label(t, df),
    )
    corr_table, data = _relationship_dataset(df, target, "relationship")

    sub_corr, sub_nn, sub_pysr, sub_slices = st.tabs(["Correlations", "Neural fit", "Symbolic regression", "Slices"])
    with sub_corr:
        _render_correlation_tab(corr_table, data)
    with sub_nn:
        _render_neural_tab(data)
    with sub_pysr:
        _render_pysr_tab(data)
    with sub_slices:
        _render_slices_tab(data)
