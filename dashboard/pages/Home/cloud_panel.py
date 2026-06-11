"""Home page cloud queue monitor panel."""

def render(ctx):
    globals().update(ctx)
    with queue_mode_tabs[1]:
        st.subheader("Cloud queues")
        st.caption(
            "Sweeps and ordering stay on this PC. **Play** runs `runner.py` locally; each experiment is submitted to the "
            "remote job API, the trained bundle is downloaded under your `result_dir`, then `main.py --eval_only` runs here."
        )
        cloud_queues = _ensure_cloud_queues()
        cloud_slots = (cloud_queues + [None] * 8)[:8]
        for row_start in (0, 4):
            cloud_cols = st.columns(4)
            for col_idx in range(4):
                idx = row_start + col_idx
                q = cloud_slots[idx]
                label = CLOUD_QUEUE_LABELS[idx]
                with cloud_cols[col_idx]:
                    if q is None:
                        bg_color, fill_color = "#2a2a2a", "#3d3d3d"
                        status = "NO QUEUE"
                        n_sweeps = 0
                        done = 0
                        total = 0
                        curr_line = "-"
                        pct = 0
                        accent = "#94a3b8"
                        qid = None
                    else:
                        status = str(q.get("status") or "idle")
                        n_sweeps = len(q.get("sweep_ids") or [])
                        done = len(q.get("completed") or [])
                        total = done + len(q.get("failed") or [])
                        cc = q.get("current")
                        curr_line = _compact_exp_line(cc) if isinstance(cc, dict) and cc else "-"
                        pct = 0
                        st_for_color = status if status in (
                            "idle", "pending", "running", "done", "cancelled", "failed",
                        ) else "pending"
                        bg_color, fill_color, accent = _queue_status_color(st_for_color)
                        qid = q.get("id")
                    queue_bar = _bar_html("Queue progress", done, total, fill=accent, text=f"{done}/{total}" if total else "-", height=7)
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
                        f'{queue_bar}'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
                    if qid and isinstance(q, dict):
                        has_sweeps = n_sweeps > 0
                        if status == "running":
                            if st.button(
                                "Pause",
                                key=f"cloud_monitor_pause_{idx}",
                                use_container_width=True,
                                type="primary",
                                help="Request cancel; runner stops after the current remote step when possible.",
                            ):
                                cloud_ql.update_cloud_queue(qid, cancel_requested=True)
                                st.rerun()
                        elif has_sweeps:
                            if st.button(
                                "Play",
                                key=f"cloud_monitor_play_{idx}",
                                use_container_width=True,
                                type="primary",
                                help="Start local runner for this cloud queue (remote train + local eval).",
                            ):
                                updates = _queue_play_updates(q)
                                updates["current_sweep_id"] = None
                                updates["current_exp_index"] = None
                                cloud_ql.update_cloud_queue(qid, **updates)
                                start_queue_runner(qid)
                                st.rerun()
                        else:
                            st.caption("Add sweeps in Configuration (assign to this cloud queue) first.")


