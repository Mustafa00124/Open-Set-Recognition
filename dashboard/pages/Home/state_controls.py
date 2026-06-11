"""Home page Streamlit selection-state helpers."""

import streamlit as st

def _home_clamp_multi_pills(state_key, options, default_if_empty):
    """Align session list with option set; empty selection â†’ default (same idea as Results & Analytics st.pills)."""
    opts = list(options)
    if not opts:
        return
    opt_set = set(opts)
    cur = st.session_state.get(state_key)
    if cur is None:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = [o for o in cur if o in opt_set]
    if not filtered:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
    else:
        st.session_state[state_key] = filtered


def _home_clamp_multi_pills_ordered(state_key, options, default_if_empty):
    """Same as _home_clamp_multi_pills but order follows `options` (for stable sweep ordering)."""
    _home_clamp_multi_pills(state_key, options, default_if_empty)
    opts = list(options)
    if not opts:
        return
    cur = st.session_state.get(state_key)
    if not isinstance(cur, list):
        return
    opt_set = set(cur)
    ordered = [o for o in opts if o in opt_set]
    st.session_state[state_key] = ordered if ordered else list(default_if_empty)


def _home_clamp_multi_pills_float(state_key, options, default_if_empty):
    """Clamp list to float presets (LR, weight decay, momentum) with stable float matching."""
    opts = list(options)
    if not opts:
        return

    def nearest(v):
        fv = float(v)
        for o in opts:
            fo = float(o)
            if abs(fo - fv) <= 1e-9 * max(1.0, abs(fo)):
                return o
        return None

    cur = st.session_state.get(state_key)
    if cur is None:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
        return
    if isinstance(cur, str):
        cur = [cur]
    elif not isinstance(cur, list):
        cur = []
    filtered = []
    for x in cur:
        n = nearest(x)
        if n is not None and n not in filtered:
            filtered.append(n)
    if not filtered:
        st.session_state[state_key] = list(default_if_empty) if default_if_empty else [opts[0]]
    else:
        st.session_state[state_key] = filtered


def _home_clamp_multi_pills_float_ordered(state_key, options, default_if_empty):
    """Float clamp + order follows `options`."""
    _home_clamp_multi_pills_float(state_key, options, default_if_empty)
    opts = list(options)
    if not opts:
        return
    cur = st.session_state.get(state_key)
    if not isinstance(cur, list):
        return

    def nearest(v):
        fv = float(v)
        for o in opts:
            fo = float(o)
            if abs(fo - fv) <= 1e-9 * max(1.0, abs(fo)):
                return o
        return None

    ordered = []
    for o in opts:
        if any(nearest(x) == o for x in cur):
            ordered.append(o)
    st.session_state[state_key] = ordered if ordered else list(default_if_empty)


def _home_clamp_neg_modes(state_key, neg_modes, default_if_empty):
    """Neg-integration presets: valid modes only, order follows neg_modes."""
    _home_clamp_multi_pills(state_key, neg_modes, default_if_empty)
    cur = st.session_state.get(state_key)
    if not isinstance(cur, list):
        return
    opt_set = set(cur)
    ordered = [m for m in neg_modes if m in opt_set]
    st.session_state[state_key] = ordered if ordered else list(default_if_empty)
