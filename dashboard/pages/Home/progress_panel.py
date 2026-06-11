"""Home page local queue progress and GPU monitor panel."""

def render(ctx):
    globals().update(ctx)
    with queue_mode_tabs[0]:
        cols = st.columns(4)
        for idx in range(4):
            q = slots[idx]
            label = QUEUE_LABELS[idx]
            with cols[idx]:
                if q is None:
                    bg_color, fill_color = "#2a2a2a", "#3d3d3d"
                    st.markdown(
                        f'<div style="border-radius:8px;border:1px solid rgba(255,255,255,0.15);padding:12px 14px;background:{bg_color};margin-bottom:8px;"><div style="font-weight:600;">{label}</div><div style="font-size:0.8rem;color:rgba(255,255,255,0.85);">NO QUEUE</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    status = q.get("status", "pending")
                    card_progress = read_progress(q["id"]) if status == "running" else None
                    vm = _derive_queue_monitor_state(q, sweeps_by_id, progress=card_progress)
                    total = vm["total"]
                    done = vm["done_count"]
                    pct = _queue_progress_pct(q)
                    bg_color, fill_color, accent = _queue_status_color(status)
                    cc_disp = vm.get("current_cfg")
                    curr_line = _compact_exp_line(cc_disp) if cc_disp else "-"
                    n_sweeps = len(q.get("sweep_ids") or [])
                    is_exp = expanded_id == q["id"]
                    focus_sweep = vm.get("focus_sweep")
                    if focus_sweep:
                        sweep_fill = "#4ade80" if focus_sweep.get("running_item") else ("#facc15" if focus_sweep.get("waiting", 0) > 0 else "#60a5fa")
                        sweep_bar = _bar_html(
                            f"{focus_sweep.get('name', 'Sweep')} remaining",
                            focus_sweep.get("done", 0),
                            focus_sweep.get("total", 0),
                            fill=sweep_fill,
                            text=f"{focus_sweep.get('remaining', 0)} left",
                            height=7,
                        )
                    else:
                        sweep_bar = _bar_html("Sweep remaining", 0, 0, fill="#94a3b8", text="-", height=7)
                    queue_bar = _bar_html("Queue progress", done, total, fill=accent, text=f"{done}/{total}" if total else "-", height=7)
                    epoch_bar = ""
                    if vm.get("current_cfg") and vm.get("epoch_total", 0) > 0:
                        epoch_bar = _bar_html(
                            "Epoch progress",
                            vm.get("epoch_now", 0),
                            vm.get("epoch_total", 0),
                            fill="#22d3ee",
                            text=f"{vm.get('epoch_now', 0)}/{vm.get('epoch_total', 0)}",
                            height=7,
                        )
                    timing_card = data.get_queue_timing_stats(q["id"])
                    sess_card_sec = _queue_session_wall_seconds(q)
                    exp_sum_card = float(timing_card.get("total_experiment_seconds") or 0)
                    time_bits_card = []
                    if sess_card_sec is not None:
                        time_bits_card.append(f"queue session {_format_duration_sec(sess_card_sec)}")
                    if exp_sum_card > 0:
                        time_bits_card.append(f"sum of experiments {_format_duration_sec(exp_sum_card)}")
                    queue_time_html = ""
                    if time_bits_card:
                        queue_time_html = (
                            f'<div style="font-size:0.72rem;color:rgba(255,255,255,0.85);margin-top:4px;">'
                            f'â± {_html_esc(" Â· ".join(time_bits_card))}</div>'
                        )
                    estimate_line = time_estimation.format_queue_estimate_label(
                        queue_time_estimates.get(q["id"]),
                        _format_duration_sec,
                    )
                    estimate_time_html = ""
                    if estimate_line:
                        estimate_time_html = (
                            f'<div style="font-size:0.72rem;color:rgba(255,255,255,0.80);margin-top:2px;">'
                            f'{_html_esc(estimate_line)}</div>'
                        )
                    focus_sw_secs = 0.0
                    if focus_sweep and focus_sweep.get("sweep_id"):
                        focus_sw_secs = float((timing_card.get("by_sweep_id") or {}).get(focus_sweep["sweep_id"]) or 0)
                    sweep_time_html = ""
                    if focus_sw_secs > 0:
                        sweep_time_html = (
                            f'<div style="font-size:0.72rem;color:rgba(255,255,255,0.78);margin-top:2px;">'
                            f'Focus sweep total: {_html_esc(_format_duration_sec(focus_sw_secs))}</div>'
                        )
                    st.markdown(
                        f'<div style="border-radius:10px;border:1px solid rgba(255,255,255,0.2);padding:14px 16px;background:{bg_color};margin-bottom:10px;position:relative;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.2);">'
                        f'<div style="position:absolute;left:0;top:0;bottom:0;width:{pct}%;background:{fill_color};opacity:0.55;"></div>'
                        f'<div style="position:relative;z-index:1;">'
                        f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">'
                        f'<span style="font-weight:700;font-size:1rem;">{label}</span>'
                        f'<span style="font-size:0.7rem;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:{accent};background:rgba(0,0,0,0.3);padding:2px 8px;border-radius:6px;">{status}</span>'
                        f'</div>'
                        f'<div style="font-size:0.8rem;color:rgba(255,255,255,0.9);">Sweeps: {n_sweeps} | {done}/{total or "-"} exp</div>'
                        f'<div style="font-size:0.75rem;color:rgba(255,255,255,0.75);margin-top:4px;">Current: {_html_esc(curr_line)}</div>'
                        f'{queue_time_html}'
                        f'{estimate_time_html}'
                        f'{sweep_time_html}'
                        f'{queue_bar}'
                        f'{sweep_bar}'
                        f'{epoch_bar}'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
                    btn_label = "Collapse" if is_exp else "Expand"
                    if st.button(btn_label, key=f"monitor_toggle_{q['id']}", use_container_width=True):
                        if is_exp:
                            st.session_state["monitor_expanded_queue_id"] = None
                        else:
                            st.session_state["monitor_expanded_queue_id"] = q["id"]
                        st.rerun()
                    # Play / Pause on the card only; use expanded panel for Rerun failed
                    has_sweeps = len(q.get("sweep_ids") or []) > 0
                    if status == "running":
                        if st.button("Pause", key=f"monitor_pause_card_{q['id']}", use_container_width=True, type="primary"):
                            data.update_queue(q["id"], cancel_requested=True)
                            st.rerun()
                    elif has_sweeps:
                        if st.button("Play", key=f"monitor_play_card_{q['id']}", use_container_width=True, type="primary"):
                            data.update_queue(q["id"], **_queue_play_updates(q))
                            start_queue_runner(q["id"])
                            st.rerun()
                    else:
                        st.caption("Add sweeps in Configuration first (sidebar).")

        # Full-width expanded panel: distinct details box (Waiting | Running | Completed | Failed) when a queue is expanded
        expanded_queue = next((x for x in queues if isinstance(x, dict) and x.get("id") == expanded_id), None) if expanded_id else None
        if expanded_queue is not None:
            q = expanded_queue
            experiments = q.get("experiments") or []
            progress = read_progress(q["id"])
            vm = _derive_queue_monitor_state(q, sweeps_by_id, progress=progress)
            current_cfg = vm.get("current_cfg") or {}
            failed_list = q.get("failed") or []
            queue_name = q.get("name") or q["id"]
            running_count = 1 if current_cfg else 0
            _, _, exp_accent = _queue_status_color(q.get("status", "pending"))
            visible_sweeps = [s for s in vm.get("sweeps", []) if s.get("running_item") or s.get("waiting", 0) > 0]
            focus_sweep = vm.get("focus_sweep")

            details = st.container(border=True)
            with details:
                timing_ex = data.get_queue_timing_stats(q["id"])
                sess_ex = _queue_session_wall_seconds(q)
                exp_sum_ex = float(timing_ex.get("total_experiment_seconds") or 0)
                timing_md_parts = []
                if sess_ex is not None:
                    timing_md_parts.append(f"Queue session wall: **{_format_duration_sec(sess_ex)}** (since Play)")
                if exp_sum_ex > 0:
                    timing_md_parts.append(f"Total experiment wall (sum): **{_format_duration_sec(exp_sum_ex)}**")
                by_sw_ex = timing_ex.get("by_sweep_id") or {}
                sw_line_parts = []
                for sid in sorted(by_sw_ex.keys()):
                    secs = float(by_sw_ex.get(sid) or 0)
                    if secs > 0:
                        sn = sweeps_by_id.get(sid, {}).get("name", sid)
                        sw_line_parts.append(f"**{sn}**: {_format_duration_sec(secs)}")
                if sw_line_parts:
                    timing_md_parts.append("Per sweep (sum of runs): " + " Â· ".join(sw_line_parts))
                estimate_md = time_estimation.format_queue_estimate_label(
                    queue_time_estimates.get(q["id"]),
                    _format_duration_sec,
                )
                if estimate_md:
                    timing_md_parts.append(f"Estimate: **{estimate_md}**")
                timing_block = ("  \n" + "  \n".join(timing_md_parts)) if timing_md_parts else ""
                st.markdown(
                    f"**Queue {queue_name}**  \n"
                    f"{vm.get('waiting_count', 0)} waiting | {running_count} running | {vm.get('done_count', 0)} done | {len(failed_list)} failed"
                    f"{timing_block}"
                )

                tab_running, tab_completed = st.tabs(["Running experiments", "Completed runs"])

                with tab_running:
                    runnable_failed_exp, skipped_failed_n = collect_runnable_failed_configs(q["id"])
                    can_rerun_failed_exp = len(runnable_failed_exp) > 0 and q.get("status") != "running"
                    rerun_help_exp = (
                        "Builds a sweep of only failed runs, **replaces** this queueâ€™s sweep list with that sweep (so Play runs just retries), clears this queueâ€™s completed/failed history, and resets progress. Old sweeps stay in the global list for re-adding if needed."
                        if can_rerun_failed_exp
                        else "No failed runs with restorable configs, or the queue is still running."
                    )
                    run_col, rerun_col, reset_col = st.columns([1, 1, 1])
                    with run_col:
                        if q.get("status") == "running":
                            if st.button("Pause", key=f"monitor_stop_{q['id']}", type="primary"):
                                data.update_queue(q["id"], cancel_requested=True)
                                st.rerun()
                        elif len(q.get("sweep_ids") or []) > 0:
                            if st.button("Play", key=f"monitor_start_{q['id']}", type="primary"):
                                data.update_queue(q["id"], **_queue_play_updates(q))
                                start_queue_runner(q["id"])
                                st.rerun()
                        else:
                            st.caption("Add sweeps in the sidebar to enable Play.")
                    with rerun_col:
                        if q.get("status") == "running":
                            st.button(
                                "Rerun failed",
                                key=f"monitor_rerun_failed_exp_dis_{q['id']}",
                                disabled=True,
                                help="Pause the queue first; the runner does not pick up new sweeps mid-run.",
                            )
                        elif st.button(
                            "Rerun failed",
                            key=f"monitor_rerun_failed_exp_go_{q['id']}",
                            disabled=not can_rerun_failed_exp,
                            help=rerun_help_exp,
                        ):
                            ok_rf, msg_rf = enqueue_rerun_failed_sweep(q["id"])
                            if ok_rf:
                                st.success(msg_rf)
                            else:
                                st.error(msg_rf)
                            st.rerun()
                    with reset_col:
                        if st.button("Reset queue", key=f"monitor_reset_queue_{q['id']}", help="Stop runner, remove all sweeps from this queue, clear results and progress; queue becomes idle."):
                            reset_queue_to_idle(q["id"])
                            st.rerun()

                    with st.expander("Configs included on **Rerun failed** (restorable failures)", expanded=False):
                        if not runnable_failed_exp:
                            st.caption(
                                "None. Failed rows need a still-present sweep definition, or configs are incomplete."
                                if (failed_list or skipped_failed_n)
                                else "No failed experiments recorded for this queue."
                            )
                        else:
                            st.caption(f"{len(runnable_failed_exp)} experiment(s), in run order:")
                            for i, cfg in enumerate(runnable_failed_exp):
                                st.caption(f"{i + 1}. {_compact_exp_line(cfg)}")
                            if skipped_failed_n:
                                st.caption(f"{skipped_failed_n} failed row(s) omitted (incomplete or missing sweep).")

                    if q.get("status") == "pending" and len(experiments) == 0:
                        st.caption("No experiments. Configure a sweep in the sidebar, then press Play to run.")

                    st.markdown(
                        _bar_html(
                            "Queue progress",
                            vm.get("done_count", 0),
                            vm.get("total", 0),
                            fill=exp_accent,
                            text=f"{vm.get('done_count', 0)}/{vm.get('total', 0)}" if vm.get("total", 0) else "-",
                            height=10,
                        ),
                        unsafe_allow_html=True,
                    )
                    if focus_sweep:
                        st.markdown(
                            _bar_html(
                                f"{focus_sweep.get('name', 'Sweep')} experiments left",
                                focus_sweep.get("done", 0),
                                focus_sweep.get("total", 0),
                                fill="#4ade80" if focus_sweep.get("running_item") else "#facc15",
                                text=f"{focus_sweep.get('remaining', 0)} left",
                                height=10,
                            ),
                            unsafe_allow_html=True,
                        )

                    st.markdown("**Running now**")
                    if current_cfg and vm.get("epoch_total", 0) > 0:
                        st.caption(_compact_exp_line(current_cfg))
                        st.markdown(
                            _bar_html(
                                "Epoch progress",
                                vm.get("epoch_now", 0),
                                vm.get("epoch_total", 0),
                                fill="#22d3ee",
                                text=f"{vm.get('epoch_now', 0)}/{vm.get('epoch_total', 0)}",
                                height=10,
                            ),
                            unsafe_allow_html=True,
                        )
                        if progress is not None and progress.get("loss") is not None:
                            st.caption(f"Loss: {progress.get('loss', 0):.4f}")
                    else:
                        st.caption("No active experiment running.")

                    st.markdown("**Sweeps in this queue**")
                    if not visible_sweeps:
                        st.caption("No sweeps waiting or running. Add sweeps from the sidebar, or nothing is left to run.")
                    for sweep_vm in visible_sweeps:
                        sid = sweep_vm["sweep_id"]
                        sname = sweep_vm["name"]
                        running_here = sweep_vm.get("running_item") is not None
                        badge = "RUNNING" if running_here else "WAITING"
                        badge_color = "#4ade80" if running_here else "#facc15"
                        title = f"{sname} | {badge} | {sweep_vm.get('remaining', 0)} left / {sweep_vm.get('total', 0)}"
                        with st.expander(title, expanded=running_here):
                            st.markdown(
                                _bar_html(
                                    "Experiments left in sweep",
                                    sweep_vm.get("done", 0),
                                    sweep_vm.get("total", 0),
                                    fill=badge_color,
                                    text=f"{sweep_vm.get('remaining', 0)} left",
                                    height=9,
                                ),
                                unsafe_allow_html=True,
                            )
                            can_remove = (not running_here) and (sweep_vm.get("done", 0) == 0)
                            if can_remove and st.button("Remove sweep", key=f"monitor_remove_sweep_{q['id']}_{sid}"):
                                new_sweep_ids = [s for s in q.get("sweep_ids") or [] if s != sid]
                                updates = {"sweep_ids": new_sweep_ids}
                                if not new_sweep_ids and q.get("status") != "running":
                                    updates["status"] = "idle"
                                data.update_queue(q["id"], **updates)
                                st.rerun()
                            running_item = sweep_vm.get("running_item")
                            if running_item:
                                st.caption(f"RUN: {_compact_exp_line(running_item['config'])}")
                            waiting_items = [it for it in sweep_vm.get("items", []) if it.get("state") == "waiting"]
                            for item in waiting_items[:40]:
                                st.caption(f"WAIT: {_compact_exp_line(item['config'])}")
                            if len(waiting_items) > 40:
                                st.caption(f"... +{len(waiting_items) - 40} more")

                with tab_completed:
                    if st.button("Clear history", key=f"monitor_clear_history_{q['id']}"):
                        data.update_queue(q["id"], completed=[], failed=[])
                        st.rerun()
                    st.caption(
                        "Every experiment from every sweep on this queue (success or failed), in order, until you **Clear history** or **Reset queue**."
                    )
                    timeline = list(reversed(data.get_queue_experiment_timeline(q["id"])))
                    if not timeline:
                        st.info("No completed runs recorded yet for this queue.")
                    else:
                        for row in timeline:
                            ok = row.get("status") == "completed"
                            label = "Completed" if ok else "Failed"
                            icon = "âœ“" if ok else "âœ—"
                            sweep_name = sweeps_by_id.get(row.get("sweep_id"), {}).get("name", row.get("sweep_id", "?"))
                            line = _compact_exp_line(row.get("config") or {})
                            ts = (row.get("finished_at") or "")[:19]
                            ws = row.get("wall_seconds")
                            ts_sub = ts
                            if ws is not None:
                                try:
                                    ts_sub = f"{ts} Â· wall {_format_duration_sec(float(ws))}"
                                except (TypeError, ValueError):
                                    pass
                            st.markdown(
                                f"{icon} **{label}** Â· `{sweep_name}` Â· {line}  \n"
                                f"<span style='opacity:0.75;font-size:0.85rem'>{_html_esc(ts_sub)}</span>",
                                unsafe_allow_html=True,
                            )
                            if not ok and (row.get("log_snippet") or "").strip():
                                with st.expander("Log snippet", expanded=False):
                                    st.code((row.get("log_snippet") or "")[-1200:])

        from dashboard.pages.components import gpu_panel

        gpu_panel.render(get_usage_fn=gpu_monitor.get_gpu_usage)

