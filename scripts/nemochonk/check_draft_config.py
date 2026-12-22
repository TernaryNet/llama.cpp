#!/usr/bin/env python3
"""The converter's reading of params.json's `mtp` block (MistralLarge5Model._draft_config), on Nano's and Flash's
blocks as the previews ship them and on blocks it must refuse by name. No weights.

    check_draft_config.py

Ends with 0 when both previews' blocks are taken, --no-mtp leaves the draft layer out, --mtp is refused, and every
block of the refused list raises a ValueError that names its key.
"""

import copy
import pathlib
import sys
import types

root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "gguf-py"))

from conversion import mistral5  # noqa: E402

DSA = {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False,
       "norm_eps": 1e-06, "fp8_indexer": True, "fp8_kv_cache": True}
# params.json of the previews (Nano 734979ee, Flash 418b84aa), the mtp blocks as stored
NANO = {"n_layers": 1, "depth": 3, "ragged_attention": None, "target_activation_layers": "-1", "norm_strategy": "megatron",
        "dspark": None, "is_moe": True, "nope": "nope", "shortcut_moe": True,
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": True,
                "ssmax_scaling": False, "norm_eps": 1e-06, "sharing": None, "fp8_indexer": True, "fp8_kv_cache": False}}
FLASH = {k: v for k, v in NANO.items() if k != "shortcut_moe"}
FLASH["dsa"] = dict(NANO["dsa"], n_heads=8)


def read(mtp, dsa=DSA, no_mtp=False, mtp_only=False):
    self = types.SimpleNamespace(no_mtp=no_mtp, mtp_only=mtp_only, DRAFT_KEYS=mistral5.MistralLarge5Model.DRAFT_KEYS,
                                 DRAFT_DSA_SAME=mistral5.MistralLarge5Model.DRAFT_DSA_SAME)
    return mistral5.MistralLarge5Model._draft_config(self, {"mtp": mtp}, dsa)


def changed(path, value):
    m = copy.deepcopy(NANO)
    at = m
    for k in path[:-1]:
        at = at[k]
    if value is KeyError:
        del at[path[-1]]
    else:
        at[path[-1]] = value
    return m


def main() -> int:
    ok = True

    def expect(cond, what):
        nonlocal ok
        print(("ok    " if cond else "FAIL  ") + what)
        ok = ok and cond

    expect(read(NANO) is not None, "Nano's block is taken")
    expect(read(FLASH, dict(DSA, n_heads=8)) is not None, "Flash's block is taken")
    expect(read(NANO, no_mtp=True) is None, "--no-mtp leaves the draft layer out")
    expect(read(None) is None, "no mtp block, no draft layer")

    refused = [
        ("mtp.n_layers", changed(["n_layers"], 2)),
        ("mtp.depth", changed(["depth"], 0)),
        ("mtp.dspark", changed(["dspark"], {"markov_rank": 1})),
        ("mtp.norm_strategy", changed(["norm_strategy"], "eagle")),
        ("mtp.norm_strategy", changed(["norm_strategy"], KeyError)),
        ("mtp.is_moe", changed(["is_moe"], False)),
        ("mtp.ragged_attention", changed(["ragged_attention"], "2048")),
        ("mtp.target_activation_layers", changed(["target_activation_layers"], "10,20")),
        ("mtp.nope", changed(["nope"], "rope")),
        ("mtp.index_share_for_mtp_iteration", changed(["index_share_for_mtp_iteration"], True)),
        ("mtp.dsa.topk", changed(["dsa", "topk"], 0)),
        ("mtp.dsa.sharing", changed(["dsa", "sharing"], "full")),
        ("mtp.dsa.n_heads", changed(["dsa", "n_heads"], 8)),
        ("mtp.dsa.head_dim", changed(["dsa", "head_dim"], 64)),
        ("mtp.dsa.fp8_indexer", changed(["dsa", "fp8_indexer"], False)),
        ("mtp.dsa.norm_eps", changed(["dsa", "norm_eps"], 1e-5)),
        ("['speculative_tokens']", changed(["speculative_tokens"], 3)),
    ]
    for key, mtp in refused:
        try:
            read(mtp)
            expect(False, f"{key} refused (it was taken)")
        except ValueError as e:
            expect(key in str(e), f"{key} refused: {e}")
    try:
        read(NANO, mtp_only=True)
        expect(False, "--mtp refused (it was taken)")
    except ValueError as e:
        expect("--mtp" in str(e), f"--mtp refused: {e}")
    print("all checks pass" if ok else "SOME CHECKS FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
