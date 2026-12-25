import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import retime_hover_free as rhf


def test_retime_compresses_hover_and_preserves_dynamic_and_tail():
    # Construct synthetic 400-tick trajectory:
    # [0:100] fast moving (v_body > 0.05), [100:250] 3.0s quasi-static hover,
    # [250:330] fast moving, [330:400] final 1.4s protected stability hold.
    T = 400
    obs = np.zeros((T, 80), dtype=np.float32)
    t_arr = np.arange(T, dtype=np.float32)
    # Moving segments advance q[:, 0] by 0.05/tick; hover & tail stay constant
    q = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        step = 0.05 if (t < 100 or (250 <= t < 330)) else 0.0
        q[t] = q[t - 1] + step
    obs[:, 0] = q
    actions = np.repeat(t_arr[:, None], 78, axis=1)

    rate = rhf.compute_hover_rate(obs, hover_speedup=3.0, protect_tail_ticks=70, smooth_window=11)
    assert np.allclose(rate[:90], 1.0)
    assert np.allclose(rate[115:235], 3.0)
    assert np.allclose(rate[260:320], 1.0)
    assert np.allclose(rate[330:], 1.0)  # protected tail hold!

    retimed = rhf.retime_actions(actions, obs, hover_speedup=3.0, protect_tail_ticks=70, smooth_window=11)
    # 150 hover ticks compressed by ~3x -> saves ~100 ticks -> length ~300
    assert 290 <= len(retimed) <= 310
    # Endpoints preserved accurately
    np.testing.assert_allclose(retimed[0], actions[0], atol=1e-4)
    np.testing.assert_allclose(retimed[-1], actions[-1], atol=2.0)

    # Identity when hover_speedup == 1.0
    ident = rhf.retime_actions(actions, obs, hover_speedup=1.0)
    np.testing.assert_array_equal(ident, actions)


def test_max_contiguous_pause_sec_excludes_tail():
    st = np.zeros((200, 46), dtype=np.float32)
    # Moving first 50 ticks, 1.0s pause [50:100], moving [100:130], 1.4s tail hold [130:200]
    for t in range(1, 50):
        st[t, 0] = st[t - 1, 0] + 0.05
    st[50:100, 0] = st[49, 0]
    for t in range(100, 130):
        st[t, 0] = st[t - 1, 0] + 0.05
    st[130:, 0] = st[129, 0]
    p = rhf.max_contiguous_pause_sec(st, tail_skip=50)
    assert 0.98 <= p <= 1.04
