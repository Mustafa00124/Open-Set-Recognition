"""Home page sidebar configuration panel."""

def render(ctx):
    globals().update(ctx)
    # ---- Configuration in sidebar (previously the Configuration tab) ----
    with st.sidebar:
        st.markdown("### Configuration")
        st.caption("Create sweeps and assign them to queues. Monitoring is on the main area.")

        # Pill selections live in session_state (buttons can't be inside form and toggle correctly)
        if "config_selected_datasets" not in st.session_state:
            st.session_state["config_selected_datasets"] = ["cifar10-100"]
        if "config_dataset_scale" not in st.session_state:
            st.session_state["config_dataset_scale"] = "large"
        if "config_workspace" not in st.session_state:
            st.session_state["config_workspace"] = "main_experiments"
        if "config_seed_list" not in st.session_state:
            st.session_state["config_seed_list"] = [2]
        if "config_known_classes_list" not in st.session_state:
            st.session_state["config_known_classes_list"] = ["5_known/variant1"]
        if "config_epochs_list" not in st.session_state:
            st.session_state["config_epochs_list"] = list(MAIN_DEFAULT_EPOCHS)

        ws_keys = workspace_keys()
        if st.session_state.get("config_workspace") not in ws_keys:
            st.session_state["config_workspace"] = ws_keys[0]
        if _HAS_ST_PILLS:
            st.pills(
                "Workspace",
                options=ws_keys,
                selection_mode="single",
                key="config_workspace",
                format_func=lambda k: WORKSPACE_CONFIGS[k]["label"],
            )
        else:
            st.caption("Workspace")
            current_ws = st.session_state["config_workspace"]
            ws_cols = st.columns(len(ws_keys))
            for i, ws_key in enumerate(ws_keys):
                label = WORKSPACE_CONFIGS[ws_key]["label"]
                if ws_cols[i].button(
                    label,
                    key=f"config_ws_btn_{ws_key}",
                    type="primary" if ws_key == current_ws else "secondary",
                ):
                    if ws_key != current_ws:
                        st.session_state["config_workspace"] = ws_key
                        st.rerun()
        selected_workspace = st.session_state["config_workspace"]
        if selected_workspace != "hp_ablation":
            st.session_state["config_use_batchnorm_list"] = [1]
            st.session_state["config_sampling_mode_list"] = ["uniform"]
        workspace_cfg = WORKSPACE_CONFIGS[selected_workspace]
        available_methods = workspace_cfg["available_methods"]
        base_methods_state_key = f"config_selected_methods_{selected_workspace}"

        # Top row: short name | Save toggle | Queue (single-select: local + cloud)
        config_slots = _ensure_fixed_queues()
        config_slots = (config_slots + [None] * 4)[:4]
        cloud_slots = _ensure_cloud_queues()
        local_queue_options = [QUEUE_LABELS[i] for i in range(4) if config_slots[i] is not None]
        cloud_queue_options = [q.get("name") for q in cloud_slots if isinstance(q, dict) and q.get("name")]
        queue_options = local_queue_options + cloud_queue_options
        queue_option_to_target = {QUEUE_LABELS[i]: config_slots[i]["id"] for i in range(4) if config_slots[i] is not None}
        for cq in cloud_slots:
            name = cq.get("name")
            if name:
                queue_option_to_target[name] = f"cloud::{cq.get('id')}"

        name_col, save_col = st.columns([1, 1])
        with name_col:
            sweep_name = st.text_input(
                "Sweep name",
                value="",
                placeholder="Blank Sweep 1 - Q1, Sweep 2 - Q1, ... (per queue) or type a custom name",
                key="config_sweep_name",
                max_chars=80,
                help="Optional custom name. Leave blank to let the dashboard generate a queue-specific sweep name.",
            )
        with save_col:
            config_save_results = st.checkbox(
                "Save results",
                value=True,
                key="config_save_results",
                help="Save metrics, graphs, and confusion matrices under the active workspace result directory.",
            )
            config_save_classifier = st.checkbox("Save classifier", value=True, key="config_save_classifier", help="When saving results, also save model weights.")
        st.write("**Queues**")
        st.caption("Choose where this sweep will be appended.")
        if queue_options:
            existing_sel = st.session_state.get("config_add_to_queue")
            if existing_sel not in queue_options:
                st.session_state["config_add_to_queue"] = queue_options[0]
            local_row = [q for q in local_queue_options][:4]
            cloud_row_1 = [q for q in cloud_queue_options][:4]
            cloud_row_2 = [q for q in cloud_queue_options][4:8]
            queue_display_name = {}
            for i, opt in enumerate(local_queue_options, start=1):
                queue_display_name[opt] = f"Local {i}"
            for i, opt in enumerate(cloud_queue_options, start=1):
                queue_display_name[opt] = f"Cloud {i}"
            flat_options = local_row + cloud_row_1 + cloud_row_2
            option_labels = [queue_display_name.get(opt, opt) for opt in flat_options]
            selected_opt = st.session_state.get("config_add_to_queue", flat_options[0])
            selected_index = flat_options.index(selected_opt) if selected_opt in flat_options else 0
            st.markdown(
                """
                <style>
                div[data-testid="stRadio"] div[role="radiogroup"] {
                    display: flex;
                    flex-wrap: wrap;
                    align-items: center;
                    column-gap: 0.75rem;
                    row-gap: 0.25rem;
                }
                div[data-testid="stRadio"] div[role="radiogroup"] > label {
                    flex: 0 0 calc((100% - 2.25rem) / 4);
                    min-width: 0 !important;
                    max-width: none !important;
                    margin-right: 0;
                    white-space: nowrap !important;
                }
                div[data-testid="stRadio"] div[role="radiogroup"] > label p,
                div[data-testid="stRadio"] div[role="radiogroup"] > label span {
                    white-space: nowrap !important;
                    word-break: normal !important;
                    overflow-wrap: normal !important;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )
            selected_label = st.radio(
                "Queues",
                options=option_labels,
                index=selected_index,
                key="config_add_to_queue_label",
                horizontal=True,
                label_visibility="collapsed",
                help="The new sweep will be appended to this queue.",
            )
            label_to_option = {queue_display_name.get(opt, opt): opt for opt in flat_options}
            add_to_queue_sel = label_to_option.get(selected_label, flat_options[0])
            st.session_state["config_add_to_queue"] = add_to_queue_sel
        else:
            add_to_queue_sel = None
            st.caption("Queue bootstrap in progress. Reload if this persists.")
        config_result_dir = workspace_cfg["result_dir"]

        st.subheader("Primary settings")
        st.caption("Click pills to select; selected are filled. These become part of the sweep.")

        # Seed pills: fixed 1..6 plus rand (10..100). Rand generates a new value on reselect.
        if "config_seed_fixed_selected" not in st.session_state:
            existing = st.session_state.get("config_seed_list", [2])
            st.session_state["config_seed_fixed_selected"] = [
                int(x) for x in existing if str(x).isdigit() and int(x) in [1, 2, 3, 4, 5, 6]
            ]
        if "config_seed_rand_selected" not in st.session_state:
            st.session_state["config_seed_rand_selected"] = False
        if "config_seed_rand_value" not in st.session_state:
            st.session_state["config_seed_rand_value"] = None

        _SEED_FIXED_OPTS = [1, 2, 3, 4, 5, 6]
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_ordered("config_seed_fixed_selected", _SEED_FIXED_OPTS, [2])
            st.pills(
                "Seed",
                options=_SEED_FIXED_OPTS,
                selection_mode="multi",
                key="config_seed_fixed_selected",
                format_func=str,
            )
            rand_selected = bool(st.session_state.get("config_seed_rand_selected", False))
            rand_value = st.session_state.get("config_seed_rand_value")
            rand_label = str(rand_value) if (rand_selected and rand_value is not None) else "rand"
            if st.button(
                rand_label,
                key="pill_seed_rand",
                type="primary" if rand_selected else "secondary",
                help="Add one random seed between 10 and 100.",
            ):
                if rand_selected:
                    st.session_state["config_seed_rand_selected"] = False
                    st.session_state["config_seed_rand_value"] = None
                else:
                    st.session_state["config_seed_rand_selected"] = True
                    st.session_state["config_seed_rand_value"] = random.randint(10, 100)
                st.rerun()
        else:
            st.write("**Seed**")
            seed_pill_cols = st.columns(7)
            fixed_seed_selected = set(st.session_state.get("config_seed_fixed_selected", []))
            for idx, seed_value in enumerate(_SEED_FIXED_OPTS):
                with seed_pill_cols[idx]:
                    is_selected = seed_value in fixed_seed_selected
                    if st.button(
                        str(seed_value),
                        key=f"pill_seed_{seed_value}",
                        type="primary" if is_selected else "secondary",
                        help=f"Include initialization seed {seed_value} as a fixed condition.",
                    ):
                        if is_selected:
                            fixed_seed_selected.discard(seed_value)
                        else:
                            fixed_seed_selected.add(seed_value)
                        st.session_state["config_seed_fixed_selected"] = sorted(fixed_seed_selected)
                        st.rerun()

            with seed_pill_cols[6]:
                rand_selected = bool(st.session_state.get("config_seed_rand_selected", False))
                rand_value = st.session_state.get("config_seed_rand_value")
                rand_label = str(rand_value) if (rand_selected and rand_value is not None) else "rand"
                if st.button(
                    rand_label,
                    key="pill_seed_rand",
                    type="primary" if rand_selected else "secondary",
                    help="Add one random seed between 10 and 100.",
                ):
                    if rand_selected:
                        st.session_state["config_seed_rand_selected"] = False
                        st.session_state["config_seed_rand_value"] = None
                    else:
                        st.session_state["config_seed_rand_selected"] = True
                        st.session_state["config_seed_rand_value"] = random.randint(10, 100)
                    st.rerun()

        seed_list = list(st.session_state.get("config_seed_fixed_selected", []))
        if st.session_state.get("config_seed_rand_selected") and st.session_state.get("config_seed_rand_value") is not None:
            seed_list.append(int(st.session_state["config_seed_rand_value"]))
        st.session_state["config_seed_list"] = seed_list
        selected_seed_text = ", ".join(str(s) for s in seed_list) if seed_list else "none"
        st.caption(f"Selected: {selected_seed_text}")

        st.session_state["config_dataset_scale"] = "large"
        selected_scale = "large"
        st.caption("Datasets: CIFAR-10 -> CIFAR-100, MNIST -> EMNIST letters, and ImageNet-64.")
        visible_datasets = (
            SMALL_DATASETS
            if selected_scale == "small"
            else (HP_LARGE_DATASETS if selected_workspace == "hp_ablation" else LARGE_DATASETS)
        )
        default_datasets = ["cifar10-100"]
        visible_dataset_list = list(visible_datasets)
        existing_single_dataset = st.session_state.get("config_selected_dataset")
        selected_dataset = existing_single_dataset if existing_single_dataset in visible_dataset_list else None
        if selected_dataset is None:
            selected_dataset = next(
                (ds for ds in st.session_state.get("config_selected_datasets", []) if ds in visible_dataset_list),
                default_datasets[0],
            )
        if selected_dataset not in visible_dataset_list:
            selected_dataset = visible_dataset_list[0]
        st.session_state["config_selected_dataset"] = selected_dataset
        st.session_state["config_selected_datasets"] = [selected_dataset]
        # Main / HP / ablation workspaces all write to the large hybrid result trees.
        if selected_workspace == "main_experiments":
            config_result_dir = "results/main_experiments/large"
        elif selected_workspace == "hp_ablation":
            config_result_dir = "results/hp_ablation/large"
        elif selected_workspace == "negative_ablation":
            config_result_dir = "results/negative_ablation/large"
        elif selected_workspace == "positive_ablation":
            config_result_dir = "results/positive_ablation/large"

        # Dataset: single-select because each large family has different conditional controls.
        if _HAS_ST_PILLS:
            picked_dataset = st.pills(
                "Dataset",
                options=visible_dataset_list,
                selection_mode="single",
                key="config_selected_dataset",
                format_func=lambda x: DATASET_DISPLAY_NAMES.get(x, str(x)).strip(),
            )
            if picked_dataset not in visible_dataset_list:
                picked_dataset = selected_dataset
            st.session_state["config_selected_datasets"] = [picked_dataset]
        else:
            st.write("**Dataset**")
            ds_cols = st.columns(len(visible_dataset_list))
            for idx, d in enumerate(visible_dataset_list):
                with ds_cols[idx]:
                    label = DATASET_DISPLAY_NAMES.get(d, d).strip()
                    selected = d == st.session_state["config_selected_dataset"]
                    if st.button(label, key=f"pill_ds_{d}", type="primary" if selected else "secondary", help=d):
                        st.session_state["config_selected_dataset"] = d
                        st.session_state["config_selected_datasets"] = [d]
                        st.rerun()
        _ds_sel = st.session_state["config_selected_datasets"]
        st.caption(f"Selected: {', '.join(DATASET_DISPLAY_NAMES.get(d, d).strip() for d in _ds_sel) or 'none'}")
        selected_dataset_for_defaults = str((_ds_sel or [""])[0]).lower()
        if st.session_state.get("config_defaults_applied_dataset") != selected_dataset_for_defaults:
            st.session_state["config_defaults_applied_dataset"] = selected_dataset_for_defaults
            if selected_dataset_for_defaults in {"mnist", "mnist-emnist", "emnist"}:
                st.session_state["config_model_selected"] = ["SimpleCNN4", "VGG11BN", "ResNet18Custom"]
                st.session_state["config_epochs_fixed_selected"] = [20]
                st.session_state["config_epochs_custom_enabled"] = False
                st.session_state["config_epochs_custom_values"] = []
                st.session_state["config_epochs_list"] = [20]
                st.session_state["config_lr_fixed_selected"] = [0.001]
                st.session_state["config_lr_custom_enabled"] = False
                st.session_state["config_lr_custom_values"] = []
                st.session_state["config_lr_list"] = [0.001]
                st.session_state["config_optimizer_selected"] = ["sgd"]
                st.session_state["config_momentum_selected"] = [0.9]
            elif selected_dataset_for_defaults == "imagenet":
                st.session_state["config_model_selected"] = ["SimpleCNN4ImageNet"]
                st.session_state["config_epochs_fixed_selected"] = [100]
                st.session_state["config_epochs_custom_enabled"] = False
                st.session_state["config_epochs_custom_values"] = []
                st.session_state["config_epochs_list"] = [100]
                st.session_state["config_lr_fixed_selected"] = [0.05]
                st.session_state["config_lr_custom_enabled"] = False
                st.session_state["config_lr_custom_values"] = []
                st.session_state["config_lr_list"] = [0.05]
                st.session_state["config_optimizer_selected"] = ["sgd"]
                st.session_state["config_momentum_selected"] = [0.9]

        # Known classes: explicit curated pools for the two hybrid datasets.
        kc_list = st.session_state["config_known_classes_list"]
        selected_datasets_for_known = list(st.session_state.get("config_selected_datasets", [])) or ["mnist"]
        if selected_scale == "large":
            st.write("**Pools**")
            st.caption("Large datasets use curated known-class pools; variants control the per-class train cap.")
            selected_large_presets = []
            if _HAS_ST_PILLS:
                for dataset_key, state_key, default_pools in (
                    ("cifar10-100", "config_large_pools_c10", ["a"]),
                    ("mnist-emnist", "config_large_pools_mnist", ["a"]),
                    ("imagenet", "config_large_pools_imagenet", ["a"]),
                ):
                    if dataset_key not in selected_datasets_for_known:
                        st.session_state[state_key] = []
                        continue
                    st.caption(DATASET_DISPLAY_NAMES.get(dataset_key, dataset_key))
                    pool_options = list(LARGE_POOL_DEFS[dataset_key].keys())
                    _home_clamp_multi_pills(state_key, pool_options, default_pools)
                    st.pills(
                        f"{DATASET_DISPLAY_NAMES.get(dataset_key, dataset_key)} pools",
                        options=pool_options,
                        selection_mode="multi",
                        key=state_key,
                        format_func=lambda x, d=dataset_key: LARGE_POOL_DEFS[d][x]["label"],
                    )
            else:
                for dataset_key, state_key, default_pools in (
                    ("cifar10-100", "config_large_pools_c10", ["a"]),
                    ("mnist-emnist", "config_large_pools_mnist", ["a"]),
                    ("imagenet", "config_large_pools_imagenet", ["a"]),
                ):
                    if dataset_key not in selected_datasets_for_known:
                        st.session_state[state_key] = []
                        continue
                    st.caption(DATASET_DISPLAY_NAMES.get(dataset_key, dataset_key))
                    pool_options = list(LARGE_POOL_DEFS[dataset_key].keys())
                    current_pools = [p for p in st.session_state.get(state_key, default_pools) if p in pool_options]
                    if not current_pools:
                        current_pools = list(default_pools)
                    cols = st.columns(max(1, min(4, len(pool_options))))
                    for idx, pool_key in enumerate(pool_options):
                        with cols[idx % len(cols)]:
                            label = LARGE_POOL_DEFS[dataset_key][pool_key]["label"]
                            selected = pool_key in current_pools
                            if st.button(
                                label,
                                key=f"pill_large_pool_{dataset_key}_{pool_key}",
                                type="primary" if selected else "secondary",
                                help=LARGE_POOL_DEFS[dataset_key][pool_key]["summary"],
                            ):
                                if selected:
                                    current_pools.remove(pool_key)
                                else:
                                    current_pools.append(pool_key)
                                if not current_pools:
                                    current_pools = list(default_pools)
                                st.session_state[state_key] = [p for p in pool_options if p in current_pools]
                                st.rerun()
                    st.session_state[state_key] = [p for p in pool_options if p in current_pools]
            st.caption("Variant")
            _variant_options = list(IMAGENET_VARIANT_OPTIONS) if selected_dataset_for_defaults == "imagenet" else list(LARGE_VARIANT_OPTIONS)
            _variant_default = ["v1000"] if selected_dataset_for_defaults == "imagenet" else ["1"]
            if _HAS_ST_PILLS:
                _home_clamp_multi_pills("config_large_variants", _variant_options, _variant_default)
                st.pills(
                    "Variant",
                    options=_variant_options,
                    selection_mode="multi",
                    key="config_large_variants",
                    format_func=lambda x: LARGE_VARIANT_LABELS.get(x, x),
                )
            else:
                current_variants = [v for v in st.session_state.get("config_large_variants", _variant_default) if v in _variant_options]
                if not current_variants:
                    current_variants = list(_variant_default)
                cols = st.columns(len(_variant_options))
                for idx, variant in enumerate(_variant_options):
                    with cols[idx % len(cols)]:
                        is_selected = variant in current_variants
                        if st.button(
                            LARGE_VARIANT_LABELS.get(variant, variant),
                            key=f"pill_large_variant_{variant}",
                            type="primary" if is_selected else "secondary",
                            help="Per-class training sample cap for each selected pool.",
                        ):
                            if is_selected:
                                current_variants.remove(variant)
                            else:
                                current_variants.append(variant)
                            if not current_variants:
                                current_variants = list(_variant_default)
                            st.session_state["config_large_variants"] = [v for v in _variant_options if v in current_variants]
                            st.rerun()
                st.session_state["config_large_variants"] = [v for v in _variant_options if v in current_variants]
            for dataset_key, state_key in (
                ("cifar10-100", "config_large_pools_c10"),
                ("mnist-emnist", "config_large_pools_mnist"),
                ("imagenet", "config_large_pools_imagenet"),
            ):
                if dataset_key not in selected_datasets_for_known:
                    continue
                for pool_key in st.session_state.get(state_key, []):
                    variant_iter = ["1"] if dataset_key == "cifar10+cifar100" else st.session_state.get("config_large_variants", _variant_default)
                    for variant in variant_iter:
                        preset_id = _large_preset_id(dataset_key, pool_key, variant)
                        if preset_id in LARGE_EXPERIMENT_PRESETS:
                            selected_large_presets.append(preset_id)
            st.session_state["config_large_experiment_presets"] = selected_large_presets
            st.session_state["config_known_classes_list"] = [
                LARGE_EXPERIMENT_PRESETS[p]["known_spec"]
                for p in selected_large_presets
                if p in LARGE_EXPERIMENT_PRESETS
            ]
            if selected_large_presets:
                st.caption("Selected: " + " | ".join(LARGE_EXPERIMENT_PRESETS[p]["label"] for p in selected_large_presets))
            else:
                st.caption("Selected: none")
            kc_list = st.session_state["config_known_classes_list"]
        else:
            if "config_large_experiment_presets" in st.session_state:
                st.session_state["config_large_experiment_presets"] = []
            st.session_state["config_large_pools_c10"] = []
            st.session_state["config_large_pools_c10c100"] = []
            st.session_state["config_large_pools_tiny"] = []
            st.session_state["config_large_pools_mnist"] = []
            st.session_state["config_large_pools_imagenet"] = []
            st.session_state["config_large_variants"] = ["1"]
            # Keep small-dataset known preset defaults sane when moving from large -> small.
            if not any("/" in str(x) and "_known" in str(x) for x in kc_list):
                st.session_state["config_known_classes_list"] = ["5_known/variant1"]
                kc_list = st.session_state["config_known_classes_list"]

        if selected_scale == "small":
            kc_list = st.session_state["config_known_classes_list"]
            if not any("/" in str(x) and "_known" in str(x) for x in kc_list):
                st.session_state["config_known_classes_list"] = ["5_known/variant1"]
                kc_list = st.session_state["config_known_classes_list"]
            st.caption("Small known presets are edited on the Data page.")
            st.caption(f"Selected: {', '.join(_known_preset_label(t) for t in kc_list) or 'none'}")
            if describe_grouped_known_token is not None and kc_list:
                for token in kc_list:
                    preview_parts = []
                    for ds_name in selected_datasets_for_known:
                        desc = describe_grouped_known_token(ds_name, token)
                        if desc:
                            preview_parts.append(f"{ds_name}: {{{desc}}}")
                    if preview_parts:
                        st.caption(f"{_known_preset_label(token)} -> {' | '.join(preview_parts)}")

        if selected_scale == "small" and False:
            grouped_tokens_set = set()
            if grouped_known_tokens_for_dataset is not None:
                for ds_name in selected_datasets_for_known:
                    for token in grouped_known_tokens_for_dataset(ds_name):
                        grouped_tokens_set.add(token)
            # Canonical order: V1 1-9, V1 50/100, V2 1-9, V2 50/100.
            canonical_order = (
                [f"{k}_known/variant1" for k in range(1, 10)]
                + ["50_known/variant1", "100_known/variant1"]
                + [f"{k}_known/variant2" for k in range(1, 10)]
                + ["50_known/variant2", "100_known/variant2"]
            )
            grouped_tokens = [t for t in canonical_order if t in grouped_tokens_set]
            if not grouped_tokens:
                st.write("**Known classes**")
            # Keep only grouped preset tokens in session (drop legacy custom values like "5")
            if grouped_tokens and kc_list:
                valid = [x for x in kc_list if x in grouped_tokens_set]
                if valid != kc_list:
                    st.session_state["config_known_classes_list"] = valid
                    st.rerun()
                kc_list = st.session_state["config_known_classes_list"]
            if grouped_tokens:
                st.caption("Select preset(s). Use Preset Editor page to modify class mappings.")
                v1_9, v2_9, v1_2050, v2_2050 = _known_class_row_tokens(grouped_tokens)
                _known_row_merge_keys = (
                    "config_known_row_v1_1_9",
                    "config_known_row_v2_1_9",
                    "config_known_row_v1_20_50",
                    "config_known_row_v2_20_50",
                )
                if _HAS_ST_PILLS:
                    row_defs = list(zip(_known_row_merge_keys, (v1_9, v2_9, v1_2050, v2_2050)))
                    _sync_known_class_rows_from_main(st.session_state["config_known_classes_list"], row_defs)
                    if v1_9:
                        st.pills(
                            "Variant 1 (1-9 classes)",
                            options=v1_9,
                            selection_mode="multi",
                            key="config_known_row_v1_1_9",
                            format_func=_known_preset_label,
                        )
                    if v2_9:
                        st.pills(
                            "Variant 2 (1-9 classes)",
                            options=v2_9,
                            selection_mode="multi",
                            key="config_known_row_v2_1_9",
                            format_func=_known_preset_label,
                        )
                    if v1_2050:
                        st.pills(
                            "Variant 1 (20 / 50 classes)",
                            options=v1_2050,
                            selection_mode="multi",
                            key="config_known_row_v1_20_50",
                            format_func=_known_preset_label,
                        )
                    if v2_2050:
                        st.pills(
                            "Variant 2 (20 / 50 classes)",
                            options=v2_2050,
                            selection_mode="multi",
                            key="config_known_row_v2_20_50",
                            format_func=_known_preset_label,
                        )
                    _merge_known_class_rows_to_main(canonical_order, grouped_tokens_set, list(_known_row_merge_keys))
                else:
                    st.write("**Known classes**")
                    kc_list = st.session_state["config_known_classes_list"]
                    for row_label, tokens_in_row in (
                        ("Variant 1 (1-9 classes)", v1_9),
                        ("Variant 2 (1-9 classes)", v2_9),
                        ("Variant 1 (20 / 50 classes)", v1_2050),
                        ("Variant 2 (20 / 50 classes)", v2_2050),
                    ):
                        if not tokens_in_row:
                            continue
                        st.caption(row_label)
                        cols = st.columns(len(tokens_in_row))
                        for idx, token in enumerate(tokens_in_row):
                            with cols[idx]:
                                label = _known_preset_label(token)
                                is_selected = token in kc_list
                                safe_key = str(token).replace("/", "_").replace(" ", "_")
                                if st.button(
                                    label,
                                    key=f"pill_known_grouped_{safe_key}",
                                    type="primary" if is_selected else "secondary",
                                    help="Known/unknown preset for the selected datasets. Edit mappings in Preset Editor.",
                                ):
                                    sel = list(kc_list)
                                    if token in sel:
                                        sel.remove(token)
                                    else:
                                        sel.append(token)
                                    st.session_state["config_known_classes_list"] = sel
                                    st.rerun()
                kc_list = st.session_state["config_known_classes_list"]
                st.caption(f"Selected: {', '.join(_known_preset_label(t) for t in kc_list) or 'none'}")
                if describe_grouped_known_token is not None and kc_list:
                    for token in kc_list:
                        preview_parts = []
                        for ds_name in selected_datasets_for_known:
                            desc = describe_grouped_known_token(ds_name, token)
                            if desc:
                                preview_parts.append(f"{ds_name}: {{{desc}}}")
                        if preview_parts:
                            st.caption(f"{_known_preset_label(token)} â†’ {' | '.join(preview_parts)}")

        _selected_dataset_keys = set(str(d).lower() for d in st.session_state.get("config_selected_datasets", []))
        _mnist_family_selected = bool(_selected_dataset_keys) and _selected_dataset_keys.issubset(
            {"mnist", "mnist-emnist", "emnist", "fashion-mnist"}
        )
        methods_family_key = "mnist" if (
            selected_workspace in {"negative_ablation", "positive_ablation"} and _mnist_family_selected
        ) else "default"
        methods_state_key = f"{base_methods_state_key}_{methods_family_key}"
        if selected_workspace == "negative_ablation" and _mnist_family_selected:
            from methods.negative_ablation import MNIST_NEGATIVE_ABLATION_METHODS

            available_methods = list(MNIST_NEGATIVE_ABLATION_METHODS)
        elif selected_workspace == "positive_ablation" and _mnist_family_selected:
            from methods.positive_ablation import MNIST_POSITIVE_ABLATION_METHODS

            available_methods = list(MNIST_POSITIVE_ABLATION_METHODS)
        valid = set(available_methods)
        current_methods = [m for m in st.session_state.get(methods_state_key, []) if m in valid]
        if not current_methods:
            current_methods = [m for m in (workspace_cfg.get("default_methods") or []) if m in valid]
        if not current_methods and selected_workspace == "negative_ablation" and _mnist_family_selected:
            current_methods = [m for m in ("Basic", "n_shuffle") if m in valid]
        if not current_methods and selected_workspace == "positive_ablation" and _mnist_family_selected:
            current_methods = [m for m in ("Basic", "p_legacy", "p_ra", "p_duplicate") if m in valid]
        if not current_methods and available_methods:
            current_methods = [available_methods[0]]
        st.session_state[methods_state_key] = current_methods

        if _HAS_ST_PILLS:
            methods_widget_key = f"{methods_state_key}_widget"
            widget_current = st.session_state.get(methods_widget_key)
            if isinstance(widget_current, str):
                widget_current = [widget_current]
            if not isinstance(widget_current, list):
                widget_current = current_methods
            widget_current = [m for m in widget_current if m in valid]
            if not widget_current:
                widget_current = current_methods
            st.session_state[methods_widget_key] = widget_current
            _home_clamp_multi_pills(
                methods_widget_key,
                available_methods,
                current_methods,
            )
            selected_methods = st.pills(
                "Method",
                options=list(available_methods),
                selection_mode="multi",
                key=methods_widget_key,
            )
            st.session_state[methods_state_key] = list(selected_methods or [])
        else:
            st.write("**Method**")
            n_method_cols = 4
            method_cols = st.columns(n_method_cols)
            for idx, m in enumerate(available_methods):
                with method_cols[idx % n_method_cols]:
                    selected = m in st.session_state[methods_state_key]
                    if st.button(
                        m,
                        key=f"pill_method_{m}",
                        type="primary" if selected else "secondary",
                        help="Evaluate this method for every selected fixed-condition configuration.",
                    ):
                        sel = list(st.session_state[methods_state_key])
                        if m in sel:
                            sel.remove(m)
                        else:
                            sel.append(m)
                        st.session_state[methods_state_key] = sel
                        st.rerun()
        st.caption(f"Selected: {', '.join(st.session_state[methods_state_key]) or 'none'}")

        # Model (architecture) pills - SCNN-64 variants are ImageNet-only
        # replacements for the normal SCNN family.
        _base_scnn_models = ["SimpleCNN", "SimpleCNN2", "SimpleCNN3", "SimpleCNN4", "SimpleCNN5"]
        _imagenet_scnn_models = [
            "SimpleCNNImageNet",
            "SimpleCNN2ImageNet",
            "SimpleCNN3ImageNet",
            "SimpleCNN4ImageNet",
            "SimpleCNN5ImageNet",
        ]
        _shared_models = [
            "VGG11BN",
            "VGG13BN",
            "VGG16BN",
            "ResNet18Custom",
            "ResNet34Custom",
            "ResNet50Custom",
        ]
        AVAILABLE_MODELS = (
            _imagenet_scnn_models + _shared_models
            if selected_dataset_for_defaults == "imagenet"
            else _base_scnn_models + _shared_models
        )
        if "config_model_selected" not in st.session_state:
            st.session_state["config_model_selected"] = ["SimpleCNN2"]
        current_model_selection = [m for m in st.session_state.get("config_model_selected", []) if m in AVAILABLE_MODELS]
        if not current_model_selection:
            current_model_selection = ["SimpleCNN4ImageNet"] if selected_dataset_for_defaults == "imagenet" else ["SimpleCNN2"]
        st.session_state["config_model_selected"] = current_model_selection
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills(
                "config_model_selected",
                AVAILABLE_MODELS,
                ["SimpleCNN4ImageNet"] if selected_dataset_for_defaults == "imagenet" else ["SimpleCNN2"],
            )
            st.pills(
                "Model",
                options=list(AVAILABLE_MODELS),
                selection_mode="multi",
                key="config_model_selected",
                format_func=lambda x: MODEL_DISPLAY_NAMES.get(x, str(x)),
            )
        else:
            st.write("**Model**")
            n_model_cols = 4
            model_cols = st.columns(n_model_cols)
            model_selected = set(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
            for idx, m in enumerate(AVAILABLE_MODELS):
                with model_cols[idx % n_model_cols]:
                    label = MODEL_DISPLAY_NAMES.get(m, m)
                    is_selected = m in model_selected
                    if st.button(label, key=f"pill_model_{m}", type="primary" if is_selected else "secondary", help=m):
                        sel = list(model_selected)
                        if m in sel:
                            sel.remove(m)
                        else:
                            sel.append(m)
                        if not sel:
                            sel = ["SimpleCNN2"]
                        st.session_state["config_model_selected"] = sel
                        st.rerun()
        _mod_sel = st.session_state.get("config_model_selected", ["SimpleCNN2"])
        st.caption(f"Selected: {', '.join(MODEL_DISPLAY_NAMES.get(m, m) for m in _mod_sel) or 'none'}")

        # Epochs: quick pills (20, 100, 200) + optional custom entry
        if "config_epochs_fixed_selected" not in st.session_state:
            existing_epochs = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS)]
            st.session_state["config_epochs_fixed_selected"] = [e for e in existing_epochs if e in [1, 20, 100, 200]]
        if "config_epochs_custom_enabled" not in st.session_state:
            st.session_state["config_epochs_custom_enabled"] = any(int(x) not in [1, 20, 100, 200] for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS))
        if "config_epochs_custom_values" not in st.session_state:
            st.session_state["config_epochs_custom_values"] = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS) if int(x) not in [1, 20, 100, 200]]

        _EPOCH_PRESETS = [1, 20, 100, 200]
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_ordered("config_epochs_fixed_selected", _EPOCH_PRESETS, MAIN_DEFAULT_EPOCHS)
            st.pills(
                "Epochs",
                options=_EPOCH_PRESETS,
                selection_mode="multi",
                key="config_epochs_fixed_selected",
                format_func=str,
            )
            custom_enabled = bool(st.session_state.get("config_epochs_custom_enabled", False))
            if st.button(
                "custom",
                key="pill_epochs_custom",
                type="primary" if custom_enabled else "secondary",
                help="Enable manual epoch values in addition to the preset epoch pills.",
            ):
                st.session_state["config_epochs_custom_enabled"] = not custom_enabled
                if custom_enabled:
                    st.session_state["config_epochs_custom_values"] = []
                st.rerun()
        else:
            st.write("**Epochs**")
            ep_pill_cols = st.columns(4)
            fixed_epochs_selected = set(st.session_state.get("config_epochs_fixed_selected", []))
            for idx, ep in enumerate(_EPOCH_PRESETS):
                with ep_pill_cols[idx]:
                    is_selected = ep in fixed_epochs_selected
                    if st.button(
                        str(ep),
                        key=f"pill_epochs_{ep}",
                        type="primary" if is_selected else "secondary",
                        help=f"Train for {ep} epochs.",
                    ):
                        if is_selected:
                            fixed_epochs_selected.discard(ep)
                        else:
                            fixed_epochs_selected.add(ep)
                        st.session_state["config_epochs_fixed_selected"] = sorted(fixed_epochs_selected)
                        st.rerun()

            with ep_pill_cols[3]:
                custom_enabled = bool(st.session_state.get("config_epochs_custom_enabled", False))
                if st.button(
                    "custom",
                    key="pill_epochs_custom",
                    type="primary" if custom_enabled else "secondary",
                    help="Enable manual epoch values in addition to the preset epoch pills.",
                ):
                    st.session_state["config_epochs_custom_enabled"] = not custom_enabled
                    if custom_enabled:
                        st.session_state["config_epochs_custom_values"] = []
                    st.rerun()

        if st.session_state.get("config_epochs_custom_enabled", False):
            custom_epochs = st.session_state.get("config_epochs_custom_values", [])
            custom_widths = [1, 2, 1] + [1] * len(custom_epochs) if custom_epochs else [1, 2, 1]
            custom_cols = st.columns(custom_widths)
            with custom_cols[0]:
                st.write("Custom")
            with custom_cols[1]:
                new_epochs = st.number_input(
                    "Epochs value",
                    min_value=1,
                    value=20,
                    key="epochs_new",
                    label_visibility="collapsed",
                    help="Add a custom epoch count to the sweep.",
                )
            with custom_cols[2]:
                add_ep_btn = st.button("Add", key="add_epochs")
            if add_ep_btn:
                if int(new_epochs) not in custom_epochs:
                    st.session_state["config_epochs_custom_values"] = custom_epochs + [int(new_epochs)]
                st.rerun()
            for i, e in enumerate(custom_epochs):
                with custom_cols[3 + i]:
                    if st.button(f"x {e}", key=f"rem_epochs_{i}", type="primary"):
                        st.session_state["config_epochs_custom_values"] = [x for j, x in enumerate(custom_epochs) if j != i]
                        st.rerun()

        epochs_list = list(st.session_state.get("config_epochs_fixed_selected", []))
        if st.session_state.get("config_epochs_custom_enabled", False):
            epochs_list.extend(st.session_state.get("config_epochs_custom_values", []))
        # De-duplicate while preserving order
        seen_epochs = set()
        ordered_epochs = []
        for e in epochs_list:
            e = int(e)
            if e not in seen_epochs:
                seen_epochs.add(e)
                ordered_epochs.append(e)
        st.session_state["config_epochs_list"] = ordered_epochs
        selected_epochs_text = ", ".join(str(e) for e in ordered_epochs) if ordered_epochs else "none"
        st.caption(f"Selected: {selected_epochs_text}")

        # Learning rate: 0.1, 0.05, 0.01, 0.001, 0.0001 + custom (like epochs)
        LR_FIXED_OPTIONS = [0.1, 0.05, 0.01, 0.001, 0.0001]
        if "config_lr_fixed_selected" not in st.session_state:
            existing_lr = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
            st.session_state["config_lr_fixed_selected"] = [x for x in existing_lr if x in LR_FIXED_OPTIONS]
        if "config_lr_custom_enabled" not in st.session_state:
            existing_lr = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
            st.session_state["config_lr_custom_enabled"] = any(x not in LR_FIXED_OPTIONS for x in existing_lr)
        if "config_lr_custom_values" not in st.session_state:
            existing_lr = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
            st.session_state["config_lr_custom_values"] = [x for x in existing_lr if x not in LR_FIXED_OPTIONS]
        if "config_lr_list" not in st.session_state:
            st.session_state["config_lr_list"] = list(MAIN_DEFAULT_LR)

        def _lr_pill_label(lr):
            lr = float(lr)
            return str(lr) if lr >= 0.01 else f"{lr:.4f}"

        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_float_ordered("config_lr_fixed_selected", LR_FIXED_OPTIONS, MAIN_DEFAULT_LR)
            st.pills(
                "Learning rate",
                options=LR_FIXED_OPTIONS,
                selection_mode="multi",
                key="config_lr_fixed_selected",
                format_func=_lr_pill_label,
            )
            lr_custom_enabled = bool(st.session_state.get("config_lr_custom_enabled", False))
            if st.button(
                "custom",
                key="pill_lr_custom",
                type="primary" if lr_custom_enabled else "secondary",
                help="Enable manual learning-rate values in addition to the preset LR pills.",
            ):
                st.session_state["config_lr_custom_enabled"] = not lr_custom_enabled
                if lr_custom_enabled:
                    st.session_state["config_lr_custom_values"] = []
                st.rerun()
        else:
            st.write("**Learning rate**")
            lr_pill_cols = st.columns(len(LR_FIXED_OPTIONS) + 1)
            lr_fixed_selected = set(st.session_state.get("config_lr_fixed_selected", []))
            for idx, lr in enumerate(LR_FIXED_OPTIONS):
                with lr_pill_cols[idx]:
                    is_selected = lr in lr_fixed_selected
                    label = _lr_pill_label(lr)
                    if st.button(
                        label,
                        key=f"pill_lr_{lr}",
                        type="primary" if is_selected else "secondary",
                        help=f"Include learning rate {lr}.",
                    ):
                        if is_selected:
                            lr_fixed_selected.discard(lr)
                        else:
                            lr_fixed_selected.add(lr)
                        st.session_state["config_lr_fixed_selected"] = sorted(lr_fixed_selected)
                        st.rerun()
            with lr_pill_cols[len(LR_FIXED_OPTIONS)]:
                lr_custom_enabled = bool(st.session_state.get("config_lr_custom_enabled", False))
                if st.button(
                    "custom",
                    key="pill_lr_custom",
                    type="primary" if lr_custom_enabled else "secondary",
                    help="Enable manual learning-rate values in addition to the preset LR pills.",
                ):
                    st.session_state["config_lr_custom_enabled"] = not lr_custom_enabled
                    if lr_custom_enabled:
                        st.session_state["config_lr_custom_values"] = []
                    st.rerun()

        if st.session_state.get("config_lr_custom_enabled", False):
            custom_lr = st.session_state.get("config_lr_custom_values", [])
            lr_custom_widths = [1, 2, 1] + [1] * len(custom_lr) if custom_lr else [1, 2, 1]
            lr_custom_cols = st.columns(lr_custom_widths)
            with lr_custom_cols[0]:
                st.write("Custom")
            with lr_custom_cols[1]:
                new_lr = st.number_input(
                    "LR value",
                    min_value=1e-6,
                    value=5e-4,
                    step=1e-5,
                    format="%.2e",
                    key="lr_new",
                    label_visibility="collapsed",
                    help="Add a custom learning rate to the sweep.",
                )
            with lr_custom_cols[2]:
                add_lr_btn = st.button("Add", key="add_lr")
            if add_lr_btn and new_lr not in custom_lr:
                st.session_state["config_lr_custom_values"] = custom_lr + [float(new_lr)]
                st.rerun()
            for i, lr_val in enumerate(custom_lr):
                with lr_custom_cols[3 + i]:
                    if st.button(f"x {lr_val:.2e}", key=f"rem_lr_{i}", type="primary"):
                        st.session_state["config_lr_custom_values"] = [x for j, x in enumerate(custom_lr) if j != i]
                        st.rerun()

        lr_list = list(st.session_state.get("config_lr_fixed_selected", []))
        if st.session_state.get("config_lr_custom_enabled", False):
            lr_list.extend(st.session_state.get("config_lr_custom_values", []))
        seen_lr = set()
        ordered_lr = []
        for x in lr_list:
            x = float(x)
            if x not in seen_lr:
                seen_lr.add(x)
                ordered_lr.append(x)
        st.session_state["config_lr_list"] = ordered_lr
        lr_caption = ", ".join(f"{x:.4f}" if x < 0.01 else str(x) for x in ordered_lr) if ordered_lr else "none"
        st.caption(f"Selected: {lr_caption}")

        optimizer_section = st.container()
        batch_size_section = st.container()

        # Weight decay default is only 0.
        if "config_weight_decay_list" not in st.session_state:
            st.session_state["config_weight_decay_list"] = [0.0]
        WEIGHT_DECAY_OPTIONS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3]

        def _wd_pill_label(wd):
            return "0" if float(wd) == 0.0 else f"{float(wd):.0e}"

        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_float_ordered("config_weight_decay_list", WEIGHT_DECAY_OPTIONS, [0.0])
            cur_wd = st.session_state.get("config_weight_decay_list")
            if isinstance(cur_wd, list) and not cur_wd:
                st.session_state["config_weight_decay_list"] = [0.0]
            st.pills(
                "Weight decay",
                options=WEIGHT_DECAY_OPTIONS,
                selection_mode="multi",
                key="config_weight_decay_list",
                format_func=_wd_pill_label,
            )
        else:
            st.write("**Weight decay**")
            wd_cols = st.columns(len(WEIGHT_DECAY_OPTIONS))
            wd_selected = set(float(x) for x in st.session_state.get("config_weight_decay_list", [0.0]))
            for idx, wd in enumerate(WEIGHT_DECAY_OPTIONS):
                with wd_cols[idx]:
                    is_selected = wd in wd_selected
                    label = _wd_pill_label(wd)
                    if st.button(
                        label,
                        key=f"pill_weight_decay_{idx}",
                        type="primary" if is_selected else "secondary",
                        help=f"Include weight decay {wd}.",
                    ):
                        if is_selected:
                            wd_selected.discard(wd)
                        else:
                            wd_selected.add(wd)
                        if not wd_selected:
                            wd_selected = {0.0}
                        st.session_state["config_weight_decay_list"] = sorted(wd_selected)
                        st.rerun()
        wd_caption = ", ".join("0" if float(x) == 0.0 else f"{float(x):.0e}" for x in st.session_state.get("config_weight_decay_list", [0.0]))
        st.caption(f"Selected: {wd_caption}")

        if "config_dropout_list" not in st.session_state:
            st.session_state["config_dropout_list"] = [0.0]
        DROPOUT_OPTIONS = [0.0, 0.1, 0.2, 0.3, 0.5]
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_float_ordered("config_dropout_list", DROPOUT_OPTIONS, [0.0])
            cur_dropout = st.session_state.get("config_dropout_list")
            if isinstance(cur_dropout, list) and not cur_dropout:
                st.session_state["config_dropout_list"] = [0.0]
            st.pills(
                "Dropout",
                options=DROPOUT_OPTIONS,
                selection_mode="multi",
                key="config_dropout_list",
                format_func=lambda x: f"{float(x):.1f}",
            )
        else:
            st.write("**Dropout**")
            dropout_cols = st.columns(len(DROPOUT_OPTIONS))
            dropout_selected = set(float(x) for x in st.session_state.get("config_dropout_list", [0.0]))
            for idx, drop_p in enumerate(DROPOUT_OPTIONS):
                with dropout_cols[idx]:
                    is_selected = drop_p in dropout_selected
                    if st.button(
                        f"{drop_p:.1f}",
                        key=f"pill_dropout_{idx}",
                        type="primary" if is_selected else "secondary",
                        help=f"Include dropout {drop_p:.1f}.",
                    ):
                        if is_selected:
                            dropout_selected.discard(drop_p)
                        else:
                            dropout_selected.add(drop_p)
                        if not dropout_selected:
                            dropout_selected = {0.0}
                        st.session_state["config_dropout_list"] = sorted(dropout_selected)
                        st.rerun()
        st.caption(
            "Selected: "
            + ", ".join(f"{float(x):.1f}" for x in st.session_state.get("config_dropout_list", [0.0]))
        )

        if "config_label_smoothing_list" not in st.session_state:
            st.session_state["config_label_smoothing_list"] = [0.0]
        LABEL_SMOOTHING_OPTIONS = [0.0, 0.05, 0.1, 0.2]
        if _HAS_ST_PILLS:
            _home_clamp_multi_pills_float_ordered("config_label_smoothing_list", LABEL_SMOOTHING_OPTIONS, [0.0])
            cur_ls = st.session_state.get("config_label_smoothing_list")
            if isinstance(cur_ls, list) and not cur_ls:
                st.session_state["config_label_smoothing_list"] = [0.0]
            st.pills(
                "Label smoothing",
                options=LABEL_SMOOTHING_OPTIONS,
                selection_mode="multi",
                key="config_label_smoothing_list",
                format_func=lambda x: f"{float(x):.2f}",
            )
        else:
            st.write("**Label smoothing**")
            ls_cols = st.columns(len(LABEL_SMOOTHING_OPTIONS))
            ls_selected = set(float(x) for x in st.session_state.get("config_label_smoothing_list", [0.0]))
            for idx, ls in enumerate(LABEL_SMOOTHING_OPTIONS):
                with ls_cols[idx]:
                    is_selected = ls in ls_selected
                    if st.button(
                        f"{ls:.2f}",
                        key=f"pill_label_smoothing_{idx}",
                        type="primary" if is_selected else "secondary",
                        help=f"Include label smoothing {ls:.2f}.",
                    ):
                        if is_selected:
                            ls_selected.discard(ls)
                        else:
                            ls_selected.add(ls)
                        if not ls_selected:
                            ls_selected = {0.0}
                        st.session_state["config_label_smoothing_list"] = sorted(ls_selected)
                        st.rerun()
        st.caption(
            "Selected: "
            + ", ".join(f"{float(x):.2f}" for x in st.session_state.get("config_label_smoothing_list", [0.0]))
        )

        if selected_workspace == "hp_ablation":
            if "config_use_batchnorm_list" not in st.session_state:
                st.session_state["config_use_batchnorm_list"] = [1]
            BATCHNORM_OPTIONS = [1, 0]

            def _bn_pill_label(v):
                return "on" if int(v) == 1 else "off"

            if _HAS_ST_PILLS:
                _home_clamp_multi_pills_ordered("config_use_batchnorm_list", BATCHNORM_OPTIONS, [1])
                cur_bn = st.session_state.get("config_use_batchnorm_list")
                if isinstance(cur_bn, list) and not cur_bn:
                    st.session_state["config_use_batchnorm_list"] = [1]
                st.pills(
                    "BatchNorm (SimpleCNN)",
                    options=BATCHNORM_OPTIONS,
                    selection_mode="multi",
                    key="config_use_batchnorm_list",
                    format_func=_bn_pill_label,
                )
            else:
                st.write("**BatchNorm (SimpleCNN)**")
                bn_cols = st.columns(len(BATCHNORM_OPTIONS))
                bn_selected = set(int(x) for x in st.session_state.get("config_use_batchnorm_list", [1]))
                for idx, bn_val in enumerate(BATCHNORM_OPTIONS):
                    with bn_cols[idx]:
                        is_selected = bn_val in bn_selected
                        if st.button(
                            _bn_pill_label(bn_val),
                            key=f"pill_batchnorm_{idx}",
                            type="primary" if is_selected else "secondary",
                            help=f"Use BatchNorm {_bn_pill_label(bn_val)}.",
                        ):
                            if is_selected:
                                bn_selected.discard(bn_val)
                            else:
                                bn_selected.add(bn_val)
                            if not bn_selected:
                                bn_selected = {1}
                            st.session_state["config_use_batchnorm_list"] = sorted(bn_selected, reverse=True)
                            st.rerun()
            st.caption(
                "Selected: "
                + ", ".join(_bn_pill_label(x) for x in st.session_state.get("config_use_batchnorm_list", [1]))
            )

            if "config_sampling_mode_list" not in st.session_state:
                st.session_state["config_sampling_mode_list"] = ["uniform"]
            SAMPLING_MODE_OPTIONS = ["uniform", "class_balanced", "class_imbalanced"]
            if _HAS_ST_PILLS:
                _home_clamp_multi_pills_ordered("config_sampling_mode_list", SAMPLING_MODE_OPTIONS, ["uniform"])
                cur_sampling = st.session_state.get("config_sampling_mode_list")
                if isinstance(cur_sampling, list) and not cur_sampling:
                    st.session_state["config_sampling_mode_list"] = ["uniform"]
                st.pills(
                    "Sampling",
                    options=SAMPLING_MODE_OPTIONS,
                    selection_mode="multi",
                    key="config_sampling_mode_list",
                )
            else:
                st.write("**Sampling**")
                sm_cols = st.columns(len(SAMPLING_MODE_OPTIONS))
                sm_selected = set(str(x) for x in st.session_state.get("config_sampling_mode_list", ["uniform"]))
                for idx, mode in enumerate(SAMPLING_MODE_OPTIONS):
                    with sm_cols[idx]:
                        is_selected = mode in sm_selected
                        if st.button(
                            mode,
                            key=f"pill_sampling_mode_{idx}",
                            type="primary" if is_selected else "secondary",
                            help=f"Include sampling mode '{mode}' in the sweep.",
                        ):
                            if is_selected:
                                sm_selected.discard(mode)
                            else:
                                sm_selected.add(mode)
                            if not sm_selected:
                                sm_selected = {"uniform"}
                            st.session_state["config_sampling_mode_list"] = sorted(sm_selected)
                            st.rerun()
            st.caption("Selected: " + ", ".join(st.session_state.get("config_sampling_mode_list", ["uniform"])))

        with optimizer_section:
            # Optimizer: sgd, adamw. Momentum pills are only relevant for sgd.
            if "config_optimizer_selected" not in st.session_state:
                st.session_state["config_optimizer_selected"] = list(MAIN_DEFAULT_OPTIMIZER)
            if "config_momentum_selected" not in st.session_state:
                st.session_state["config_momentum_selected"] = list(MAIN_DEFAULT_MOMENTUM)

            _OPT_PRESETS = ["sgd", "adamw"]
            if _HAS_ST_PILLS:
                _home_clamp_multi_pills("config_optimizer_selected", _OPT_PRESETS, MAIN_DEFAULT_OPTIMIZER)
                cur_opt = st.session_state.get("config_optimizer_selected")
                if isinstance(cur_opt, list) and not cur_opt:
                    st.session_state["config_optimizer_selected"] = list(MAIN_DEFAULT_OPTIMIZER)
                st.pills(
                    "Optimizer",
                    options=_OPT_PRESETS,
                    selection_mode="multi",
                    key="config_optimizer_selected",
                )
            else:
                st.write("**Optimizer**")
                opt_cols = st.columns(3)
                optimizer_selected = set(st.session_state.get("config_optimizer_selected", MAIN_DEFAULT_OPTIMIZER))
                for idx, opt in enumerate(_OPT_PRESETS):
                    with opt_cols[idx]:
                        is_selected = opt in optimizer_selected
                        if st.button(
                            opt,
                            key=f"pill_optimizer_{opt}",
                            type="primary" if is_selected else "secondary",
                            help=f"Include optimizer {opt} in the sweep.",
                        ):
                            if is_selected:
                                optimizer_selected.discard(opt)
                            else:
                                optimizer_selected.add(opt)
                            if not optimizer_selected:
                                optimizer_selected.add("adamw")
                            st.session_state["config_optimizer_selected"] = sorted(optimizer_selected)
                            st.rerun()
            st.caption(f"Selected: {', '.join(st.session_state.get('config_optimizer_selected', MAIN_DEFAULT_OPTIMIZER)) or 'none'}")

            if "sgd" in st.session_state.get("config_optimizer_selected", []):
                MOMENTUM_OPTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
                if _HAS_ST_PILLS:
                    _home_clamp_multi_pills_float_ordered("config_momentum_selected", MOMENTUM_OPTIONS, MAIN_DEFAULT_MOMENTUM)
                    cur_mom = st.session_state.get("config_momentum_selected")
                    if isinstance(cur_mom, list) and not cur_mom:
                        st.session_state["config_momentum_selected"] = list(MAIN_DEFAULT_MOMENTUM)
                    st.pills(
                        "Momentum (for SGD)",
                        options=MOMENTUM_OPTIONS,
                        selection_mode="multi",
                        key="config_momentum_selected",
                        format_func=str,
                    )
                else:
                    st.write("**Momentum** (for SGD)")
                    mom_cols = st.columns(len(MOMENTUM_OPTIONS))
                    momentum_selected = set(st.session_state.get("config_momentum_selected", MAIN_DEFAULT_MOMENTUM))
                    for idx, mom in enumerate(MOMENTUM_OPTIONS):
                        with mom_cols[idx]:
                            is_selected = mom in momentum_selected
                            if st.button(
                                str(mom),
                                key=f"pill_momentum_{mom}",
                                type="primary" if is_selected else "secondary",
                                help=f"Use momentum {mom} for SGD runs.",
                            ):
                                if is_selected:
                                    momentum_selected.discard(mom)
                                else:
                                    momentum_selected.add(mom)
                                st.session_state["config_momentum_selected"] = sorted(momentum_selected) if momentum_selected else list(MAIN_DEFAULT_MOMENTUM)
                                st.rerun()
                st.caption(f"Selected: {', '.join(str(m) for m in st.session_state.get('config_momentum_selected', MAIN_DEFAULT_MOMENTUM))}")

        with batch_size_section:
            # Batch size: pills 16, 32, 64, 128, 256
            if "config_batch_size_selected" not in st.session_state:
                st.session_state["config_batch_size_selected"] = [64]
            BATCH_SIZE_OPTIONS = [16, 32, 64, 128, 256]
            if _HAS_ST_PILLS:
                _home_clamp_multi_pills_ordered("config_batch_size_selected", BATCH_SIZE_OPTIONS, [64])
                cur_bs = st.session_state.get("config_batch_size_selected")
                if isinstance(cur_bs, list) and not cur_bs:
                    st.session_state["config_batch_size_selected"] = [64]
                st.pills(
                    "Batch size",
                    options=BATCH_SIZE_OPTIONS,
                    selection_mode="multi",
                    key="config_batch_size_selected",
                    format_func=str,
                )
            else:
                st.write("**Batch size**")
                bs_cols = st.columns(len(BATCH_SIZE_OPTIONS))
                batch_size_selected = set(st.session_state.get("config_batch_size_selected", [64]))
                for idx, bs in enumerate(BATCH_SIZE_OPTIONS):
                    with bs_cols[idx]:
                        is_selected = bs in batch_size_selected
                        if st.button(
                            str(bs),
                            key=f"pill_batch_size_{bs}",
                            type="primary" if is_selected else "secondary",
                            help=f"Include batch size {bs}.",
                        ):
                            if is_selected:
                                batch_size_selected.discard(bs)
                            else:
                                batch_size_selected.add(bs)
                            if not batch_size_selected:
                                batch_size_selected.add(64)
                            st.session_state["config_batch_size_selected"] = sorted(batch_size_selected)
                            st.rerun()
            st.caption(f"Selected: {', '.join(str(x) for x in st.session_state.get('config_batch_size_selected', [64]))}")

        # Negative-ablation specific controls (outside Advanced settings).
        neg_integration_list_str = "kplus1"
        contrastive_lambda_list_str = "0.2"
        contrastive_margin_list_str = "0.0"
        if selected_workspace == "negative_ablation":
            neg_modes = ["kplus1", "k", "kk"]
            if "config_neg_integration_selected" not in st.session_state:
                defaults = list(workspace_cfg.get("default_neg_integration", ["kplus1"]))
                st.session_state["config_neg_integration_selected"] = [m for m in defaults if m in neg_modes] or ["kplus1"]

            if _HAS_ST_PILLS:
                _home_clamp_neg_modes("config_neg_integration_selected", neg_modes, ["kplus1"])
                st.pills(
                    "Negative integration",
                    options=neg_modes,
                    selection_mode="multi",
                    key="config_neg_integration_selected",
                )
            else:
                st.write("**Negative integration**")
                neg_cols = st.columns(len(neg_modes))
                selected_neg_modes = set(st.session_state.get("config_neg_integration_selected", []))
                for idx, mode in enumerate(neg_modes):
                    with neg_cols[idx]:
                        is_selected = mode in selected_neg_modes
                        if st.button(
                            mode,
                            key=f"pill_neg_mode_{mode}",
                            type="primary" if is_selected else "secondary",
                        ):
                            if is_selected:
                                selected_neg_modes.discard(mode)
                            else:
                                selected_neg_modes.add(mode)
                            if not selected_neg_modes:
                                selected_neg_modes.add("kplus1")
                            st.session_state["config_neg_integration_selected"] = [m for m in neg_modes if m in selected_neg_modes]
                            st.rerun()
            selected_neg_modes = st.session_state.get("config_neg_integration_selected", ["kplus1"])
            neg_integration_list_str = " ".join(selected_neg_modes)
            st.caption(f"Selected: {', '.join(selected_neg_modes)}")
            # BLS / EVT unknown detection (computed for all integration types when enabled)
            st.write("**Unknown detection**")
            st.checkbox(
                "Compute BLS & EVT",
                value=True,
                key="config_compute_bls_evt",
                help="Compute BLS and EVT unknown accuracy for all integration types (k, kk, k+1).",
            )
            st.caption("BLS and EVT use MLS (max known logits; k+1 excludes unknown head) from training data. Shown in Results under Binary OS acc â†’ BLS / EVT.")

        st.session_state["config_ssl_method"] = "none"
        ssl_method = "none"
        ssl_epochs = 10
        ssl_lr = 1e-3
        ssl_weight_decay = 1e-5
        ssl_temperature = 0.2
        ssl_mask_ratio = 0.4
        ssl_mask_block_size = 4
        ssl_freeze_backbone = False

        with st.expander("Advanced settings (grid/device)", expanded=False):
            grid_size_list_str = st.text_input(
                "Grid size list (space-separated)",
                value="2",
                help="Only used by shuffle-based negative methods. Provide one or more grid sizes separated by spaces.",
            )
            device = st.text_input("Device", value="cuda:0", help="Execution device passed to training, for example `cuda:0` or `cpu`.")
            datadir = st.text_input("Data directory", value=str(PROJECT_ROOT / "data"), help="Root folder containing the datasets used by training.")
            save_sample_images = st.checkbox(
                "Save sample images",
                value=False,
                help="Save augmentation preview images for inspection. Mainly useful for debugging transformations.",
            )

        with st.form("config_form"):
            # Live estimate: total experiments generated by current selections.
            total_experiments = None
            total_epochs_sweep = None
            try:
                _dataset_list = st.session_state.get("config_selected_datasets", [])
                _selected_method_list = st.session_state.get(methods_state_key, [])
                _method_list = resolve_workspace_methods(selected_workspace, _selected_method_list)
                _init_seed_list = list(st.session_state.get("config_seed_list", [2]))
                _known_classes_list_str = " ".join(str(x) for x in st.session_state.get("config_known_classes_list", ["5_known/variant1"]))
                _epochs_classifier_list = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS)]
                _batchsize_list = list(st.session_state.get("config_batch_size_selected", [64]))
                _cd_lr_list = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
                _weight_decay_list = [float(x) for x in st.session_state.get("config_weight_decay_list", [0.0])]
                _dropout_list = [float(x) for x in st.session_state.get("config_dropout_list", [0.0])]
                _label_smoothing_list = [float(x) for x in st.session_state.get("config_label_smoothing_list", [0.0])]
                _sampling_mode_list = [str(x) for x in st.session_state.get("config_sampling_mode_list", ["uniform"])]
                if selected_workspace != "hp_ablation":
                    _sampling_mode_list = ["uniform"]
                _use_batchnorm_list = [int(x) for x in st.session_state.get("config_use_batchnorm_list", [1])]
                _model_list = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
                _optimizer_list = list(st.session_state.get("config_optimizer_selected", MAIN_DEFAULT_OPTIMIZER))
                _momentum_list = list(st.session_state.get("config_momentum_selected", MAIN_DEFAULT_MOMENTUM)) if "sgd" in _optimizer_list else list(MAIN_DEFAULT_MOMENTUM)
                _grid_size_list = config_builder.parse_int_list(grid_size_list_str)
                _neg_integration_list = config_builder.parse_str_list(neg_integration_list_str)
                _contrastive_lambda_list = config_builder.parse_float_list(contrastive_lambda_list_str)
                _contrastive_margin_list = config_builder.parse_float_list(contrastive_margin_list_str)
                _compute_bls_evt = st.session_state.get("config_compute_bls_evt", True)
                _optional_cfg_kwargs = {
                    "neg_integration_list": _neg_integration_list,
                    "contrastive_lambda_list": _contrastive_lambda_list,
                    "contrastive_margin_list": _contrastive_margin_list,
                    "compute_bls_evt": _compute_bls_evt,
                    "ssl_method": ssl_method,
                    "ssl_epochs": int(ssl_epochs),
                    "ssl_lr": float(ssl_lr),
                    "ssl_weight_decay": float(ssl_weight_decay),
                    "ssl_temperature": float(ssl_temperature),
                    "ssl_mask_ratio": float(ssl_mask_ratio),
                    "ssl_mask_block_size": int(ssl_mask_block_size),
                    "ssl_freeze_backbone": bool(ssl_freeze_backbone),
                }
                _supported_kwargs = set(inspect.signature(config_builder.build_configs).parameters.keys())
                _filtered_optional_kwargs = {k: v for k, v in _optional_cfg_kwargs.items() if k in _supported_kwargs}
                _configs_preview = config_builder.build_configs(
                    _method_list, _dataset_list, _known_classes_list_str,
                    _init_seed_list, _batchsize_list, _cd_lr_list, _weight_decay_list, _dropout_list, _label_smoothing_list, _sampling_mode_list, _use_batchnorm_list, _epochs_classifier_list,
                    _model_list, _optimizer_list, _momentum_list, _grid_size_list,
                    device, datadir, config_save_results, config_save_classifier if config_save_results else False, config_result_dir, save_sample_images,
                    **_filtered_optional_kwargs,
                )
                total_experiments = len(_configs_preview)
                total_epochs_sweep = sum(int(c.get("epochs_classifier", 0) or 0) for c in _configs_preview)
            except Exception:
                total_experiments = None
                total_epochs_sweep = None
            cnt_col, ep_col = st.columns(2)
            with cnt_col:
                if total_experiments is None:
                    st.caption("Total experiments: â€”")
                else:
                    st.caption(f"Total experiments: **{total_experiments}**")
            with ep_col:
                if total_epochs_sweep is None:
                    st.caption("Total epochs: â€”")
                else:
                    st.caption(f"Total epochs: **{total_epochs_sweep}**")
            submitted = st.form_submit_button("Create Full Sweep")

        if submitted:
            dataset_list = st.session_state.get("config_selected_datasets", [])
            selected_method_list = st.session_state.get(methods_state_key, [])
            method_list = resolve_workspace_methods(selected_workspace, selected_method_list)
            if not selected_method_list:
                st.error("Select at least one method (click the method pills above).")
            elif not dataset_list:
                st.error("Select at least one dataset (click the dataset pills above).")
            elif not st.session_state.get("config_seed_list"):
                st.error("Select at least one seed pill.")
            elif not st.session_state.get("config_known_classes_list"):
                st.error("Select at least one known-class preset (click the pills above).")
            elif not st.session_state.get("config_epochs_list"):
                st.error("Add at least one epochs value (number + Add).")
            elif not queue_options or not add_to_queue_sel:
                st.error("Queues A/B/C/D are not ready yet. Please reload the app.")
            elif not st.session_state.get("config_model_selected"):
                st.error("Select at least one model (click the model pills above).")
            elif not st.session_state.get("config_lr_list"):
                st.error("Select at least one learning rate (click the learning rate pills above).")
            elif not st.session_state.get("config_weight_decay_list"):
                st.error("Select at least one weight decay value.")
            elif not st.session_state.get("config_dropout_list"):
                st.error("Select at least one dropout value.")
            elif not st.session_state.get("config_label_smoothing_list"):
                st.error("Select at least one label smoothing value.")
            elif selected_workspace == "hp_ablation" and not st.session_state.get("config_sampling_mode_list"):
                st.error("Select at least one sampling mode.")
            elif selected_workspace == "hp_ablation" and not st.session_state.get("config_use_batchnorm_list"):
                st.error("Select at least one BatchNorm setting.")
            elif not st.session_state.get("config_optimizer_selected"):
                st.error("Select at least one optimizer (sgd or adamw).")
            else:
                try:
                    init_seed_list = list(st.session_state.get("config_seed_list", [2]))
                    known_classes_list_str = " ".join(str(x) for x in st.session_state.get("config_known_classes_list", ["5_known/variant1"]))
                    epochs_classifier_list = [int(x) for x in st.session_state.get("config_epochs_list", MAIN_DEFAULT_EPOCHS)]
                    batchsize_list = list(st.session_state.get("config_batch_size_selected", [64]))
                    batchsize_list_str = " ".join(str(x) for x in batchsize_list)
                    cd_lr_list = [float(x) for x in st.session_state.get("config_lr_list", MAIN_DEFAULT_LR)]
                    weight_decay_list = [float(x) for x in st.session_state.get("config_weight_decay_list", [0.0])]
                    dropout_list = [float(x) for x in st.session_state.get("config_dropout_list", [0.0])]
                    label_smoothing_list = [float(x) for x in st.session_state.get("config_label_smoothing_list", [0.0])]
                    sampling_mode_list = [str(x) for x in st.session_state.get("config_sampling_mode_list", ["uniform"])]
                    if selected_workspace != "hp_ablation":
                        sampling_mode_list = ["uniform"]
                    use_batchnorm_list = [int(x) for x in st.session_state.get("config_use_batchnorm_list", [1])]
                    model_list_parsed = list(st.session_state.get("config_model_selected", ["SimpleCNN2"]))
                    optimizer_list = list(st.session_state.get("config_optimizer_selected", MAIN_DEFAULT_OPTIMIZER))
                    momentum_list = list(st.session_state.get("config_momentum_selected", MAIN_DEFAULT_MOMENTUM)) if "sgd" in st.session_state.get("config_optimizer_selected", []) else list(MAIN_DEFAULT_MOMENTUM)
                    grid_size_list = config_builder.parse_int_list(grid_size_list_str)
                    model_list_str = " ".join(model_list_parsed)
                    cd_lr_list_str = " ".join(str(x) for x in cd_lr_list)
                    weight_decay_list_str = " ".join(str(x) for x in weight_decay_list)
                    dropout_list_str = " ".join(str(x) for x in dropout_list)
                    label_smoothing_list_str = " ".join(str(x) for x in label_smoothing_list)
                    sampling_mode_list_str = " ".join(str(x) for x in sampling_mode_list)
                    use_batchnorm_list_str = " ".join(str(int(x)) for x in use_batchnorm_list)
                    optimizer_list_str = " ".join(optimizer_list)
                    momentum_list_str = " ".join(str(m) for m in momentum_list)
                    neg_integration_list = config_builder.parse_str_list(neg_integration_list_str)
                    contrastive_lambda_list = config_builder.parse_float_list(contrastive_lambda_list_str)
                    contrastive_margin_list = config_builder.parse_float_list(contrastive_margin_list_str)
                except Exception as e:
                    st.error(f"Invalid list values: {e}")
                else:
                    compute_bls_evt = st.session_state.get("config_compute_bls_evt", True)
                    optional_cfg_kwargs = {
                        "neg_integration_list": neg_integration_list,
                        "contrastive_lambda_list": contrastive_lambda_list,
                        "contrastive_margin_list": contrastive_margin_list,
                        "compute_bls_evt": compute_bls_evt,
                        "ssl_method": ssl_method,
                        "ssl_epochs": int(ssl_epochs),
                        "ssl_lr": float(ssl_lr),
                        "ssl_weight_decay": float(ssl_weight_decay),
                        "ssl_temperature": float(ssl_temperature),
                        "ssl_mask_ratio": float(ssl_mask_ratio),
                        "ssl_mask_block_size": int(ssl_mask_block_size),
                        "ssl_freeze_backbone": bool(ssl_freeze_backbone),
                    }
                    supported_kwargs = set(inspect.signature(config_builder.build_configs).parameters.keys())
                    filtered_optional_kwargs = {k: v for k, v in optional_cfg_kwargs.items() if k in supported_kwargs}
                    experiments = config_builder.build_configs(
                        method_list, dataset_list, known_classes_list_str,
                        init_seed_list, batchsize_list, cd_lr_list, weight_decay_list, dropout_list, label_smoothing_list, sampling_mode_list, use_batchnorm_list, epochs_classifier_list,
                        model_list_parsed, optimizer_list, momentum_list, grid_size_list,
                        device, datadir, config_save_results, config_save_classifier if config_save_results else False, config_result_dir, save_sample_images,
                        **filtered_optional_kwargs,
                    )
                    if not experiments:
                        st.warning("No experiments generated.")
                    else:
                        selected_target = queue_option_to_target.get(add_to_queue_sel)
                        if not selected_target and queue_options:
                            selected_target = queue_option_to_target.get(queue_options[0])
                        is_cloud_target = str(selected_target).startswith("cloud::")
                        target_queue = None if is_cloud_target else (data.get_queue(selected_target) if selected_target else None)
                        if (not is_cloud_target) and not target_queue:
                            st.error("Could not resolve the target queue for this sweep.")
                        else:
                            if is_cloud_target:
                                q_tag = _cloud_queue_label_to_tag(add_to_queue_sel)
                            else:
                                q_tag = _queue_slot_q_tag(target_queue)
                            n = _next_sweep_index_for_q_tag(q_tag)
                            sweep_id = f"sweep-{n}-{q_tag}"
                            name = (sweep_name or "").strip() or f"Sweep {n} - {q_tag}"
                            params = {
                                "workspace": selected_workspace,
                                "selected_method_list": selected_method_list,
                                "method_list": method_list, "dataset_list": dataset_list, "known_classes_list_str": known_classes_list_str,
                                "init_seed_list_str": " ".join(str(s) for s in init_seed_list), "epochs_classifier_list_str": " ".join(str(e) for e in epochs_classifier_list),
                                "batchsize_list_str": batchsize_list_str, "cd_lr_list_str": cd_lr_list_str, "model_list_str": model_list_str,
                                "weight_decay_list_str": weight_decay_list_str,
                                "dropout_list_str": dropout_list_str,
                                "label_smoothing_list_str": label_smoothing_list_str,
                                "sampling_mode_list_str": sampling_mode_list_str,
                                "use_batchnorm_list_str": use_batchnorm_list_str,
                                "optimizer_list_str": optimizer_list_str, "momentum_list_str": momentum_list_str, "grid_size_list_str": grid_size_list_str,
                                "neg_integration_list_str": neg_integration_list_str,
                                "contrastive_lambda_list_str": contrastive_lambda_list_str,
                                "contrastive_margin_list_str": contrastive_margin_list_str,
                                "ssl_method": ssl_method,
                                "ssl_epochs": int(ssl_epochs),
                                "ssl_lr": float(ssl_lr),
                                "ssl_weight_decay": float(ssl_weight_decay),
                                "ssl_temperature": float(ssl_temperature),
                                "ssl_mask_ratio": float(ssl_mask_ratio),
                                "ssl_mask_block_size": int(ssl_mask_block_size),
                                "ssl_freeze_backbone": bool(ssl_freeze_backbone),
                                "device": device, "datadir": datadir, "save_results": config_save_results, "save_classifier": config_save_classifier if config_save_results else False,
                                "result_dir": config_result_dir, "save_sample_images": save_sample_images,
                                "compute_bls_evt": compute_bls_evt,
                            }
                            sweep = {"id": sweep_id, "name": name, "created_at": datetime.now().isoformat(), "params": params}
                            sweeps = data.load_sweeps()
                            sweeps.append(sweep)
                            data.save_sweeps(sweeps)
                            if is_cloud_target:
                                cloud_queue_id = str(selected_target).split("::", 1)[1]
                                cloud_qs = _ensure_cloud_queues()
                                for cq in cloud_qs:
                                    if cq.get("id") == cloud_queue_id:
                                        cq["sweep_ids"] = list(cq.get("sweep_ids") or []) + [sweep_id]
                                        if cq.get("status") == "idle":
                                            cq["status"] = "pending"
                                        break
                                _save_cloud_queues(cloud_qs)
                            else:
                                qu = target_queue
                                new_sweep_ids = list(qu.get("sweep_ids") or []) + [sweep_id]
                                updates = {"sweep_ids": new_sweep_ids}
                                if qu.get("status") == "idle":
                                    updates["status"] = "pending"
                                data.update_queue(selected_target, **updates)
                            added_to = add_to_queue_sel
                            st.success(f"**Sweep created:** {name} ({len(experiments)} experiments). Added to **{added_to}**. See **Queues** on the main area.")

