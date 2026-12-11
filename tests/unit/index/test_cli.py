"""The index command line hands a dataset stage its inputs and output correctly."""

import functools
import sys


def test_dataset_stage_gets_out_by_keyword(monkeypatch, tmp_path):
    import anri.utils
    from anri.index import __main__ as cli

    real, skip = cli.STAGES["histogram"]
    seen = {}

    @functools.wraps(real)
    def stage(analysisroot, sample, dataset, out=None, **kwargs):
        seen.update(analysisroot=analysisroot, sample=sample, dataset=dataset, out=out)
        return out

    monkeypatch.setitem(cli.STAGES, "histogram", (stage, skip))
    monkeypatch.setattr(anri.utils, "setup", lambda **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["anri.index", "histogram", str(tmp_path), "s", "d", "--outdir", str(tmp_path)])
    cli.main()
    assert seen == {"analysisroot": str(tmp_path), "sample": "s", "dataset": "d",
                    "out": str(tmp_path / "s_d_histogram.h5")}
