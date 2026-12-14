import json

from tdt import detect, run, synth, to_coco, train, tune


def test_full_cli_pipeline_on_fake_data(tmp_path):
    root = synth.make_dataset(tmp_path / "AntiUAV410", per_split={"train": 2, "val": 2, "test": 1}, n=40)
    coco = tmp_path / "coco"
    to_coco.main(["--root", str(root), "--out", str(coco), "--stride", "5", "--neg-stride", "5"])
    stats = json.loads((coco / "stats.json").read_text())
    assert stats["classes"] == ["drone"] and stats["train"]["boxes"] > 0 and stats["train"]["empty_images"] > 0
    ann = json.loads((coco / "train" / "_annotations.coco.json").read_text())
    assert all(im["sequence"].startswith("synth_train") for im in ann["images"])   # no val/test leakage
    assert (coco / "test").resolve() == (coco / "valid").resolve()

    cache_root = tmp_path / "cache"
    for split in ("val", "test"):
        detect.main(["--root", str(root), "--split", split, "--name", "oracle", "--detector", "oracle",
                     "--out", str(cache_root)])
    cfg = tmp_path / "tuned.json"
    tune.main(["--root", str(root), "--cache", "oracle", "--trials", "6", "--workers", "1",
               "--cache-root", str(cache_root), "--out", str(cfg)])
    tuned = json.loads(cfg.read_text())
    assert tuned["split"] == "val" and tuned["val_mSA"] >= tuned["default_val_mSA"]

    out = tmp_path / "results"
    run.main(["--root", str(root), "--split", "test", "--cache", "oracle", "--config", str(cfg),
              "--att-dir", str(root / "annos" / "test" / "att"), "--cache-root", str(cache_root), "--out", str(out)])
    rep = json.loads((out / "oracle" / "AntiUAV410" / "test" / "tuned" / "report.json").read_text())
    assert 0 <= rep["mSA"] <= 1 and "DBC" in rep["per_attribute"]
    res = json.loads((out / "oracle" / "AntiUAV410" / "test" / "tuned" / "synth_test_00.txt").read_text())["res"]
    assert len(res) == 40


def test_cst_flavour_is_scored_with_cst_rules(tmp_path):
    root = synth.make_dataset(tmp_path / "CST-AntiUAV", flavour="cst", per_split={"test": 1}, n=30)
    seqs = run.load_split(root / "test")
    assert run.variant_for(seqs) == "cst"


def test_train_dry_run_keeps_mps_fixes(tmp_path, capsys):
    (tmp_path / "stats.json").write_text(json.dumps({"classes": ["drone"]}))
    train.main(["--data", str(tmp_path), "--dry-run"])
    s = json.loads(capsys.readouterr().out)
    assert s["multi_scale"] == "off" and s["checkpoint_interval"] == 1 and s["class_names"] == ["drone"]
