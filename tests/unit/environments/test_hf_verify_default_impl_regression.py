"""Regression test for HFVerifyWorker.verify default math_verify_impl handling."""

from nemo_rl.environments.math_environment import HFVerifyWorker


def test_hf_verify_worker_uses_default_hf_math_verify_when_kwarg_omitted():
    """Omitting math_verify_impl must default to hf_math_verify instead of raising ValueError and returning 0.0."""
    worker_cls = getattr(
        getattr(HFVerifyWorker, "__ray_metadata__", None),
        "modified_class",
        HFVerifyWorker,
    )
    worker = worker_cls.__new__(worker_cls)
    worker.verify_func = lambda gt, resp: (1.0 if gt[0] == resp[0] else 0.0, resp)

    scores_default = worker.verify(["\\boxed{4}"], ["4"])
    scores_explicit = worker.verify(
        ["\\boxed{4}"], ["4"], math_verify_impl="hf_math_verify"
    )
    assert scores_default == [1.0]
    assert scores_explicit == [1.0]
