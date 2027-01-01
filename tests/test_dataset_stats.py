"""dataset_stats.py testleri (sentetik veri; kamera ve sklearn gerekmez)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset_stats import dataset_summary, format_summary, main  # noqa: E402
from gesture import CSV_BASLIK, OZELLIK_SAYISI  # noqa: E402


def _row(v):
    return [float(v)] * OZELLIK_SAYISI


def test_counts_shares_and_segments_per_label():
    # 0,0 | 5 | 0 | 5,5  -> etiket 0: 3 satır 2 bölüm, etiket 5: 3 satır 2 bölüm
    y = [0, 0, 5, 0, 5, 5]
    X = [_row(i) for i in range(len(y))]
    s = dataset_summary(X, y)
    assert s["n"] == 6
    assert s["per_label"][0] == {"count": 3, "share": 0.5, "segments": 2}
    assert s["per_label"][5]["segments"] == 2
    assert s["missing_labels"] == [1, 2, 3, 4]
    assert s["imbalance_ratio"] == 1.0
    assert any("Hiç kaydı olmayan" in w for w in s["warnings"])
    assert not any("Tek bölümde" in w for w in s["warnings"])


def test_warns_on_single_segment_imbalance_and_conflicts():
    y = [0] * 8 + [1, 1]
    X = [_row(0)] * 3 + [_row(i) for i in range(1, 6)] + [_row(0), _row(9)]
    s = dataset_summary(X, y, max_imbalance=3)
    assert s["imbalance_ratio"] == 4.0
    assert s["duplicate_rows"] == 2          # _row(0) etiket 0 ile üç kez
    assert s["conflicting_rows"] == 1        # _row(0) hem 0 hem 1
    text = " ".join(s["warnings"])
    assert "Tek bölümde" in text and "dengesizliği" in text and "çelişkisi" in text
    assert "Uyarılar:" in format_summary(s)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        dataset_summary([], [])
    with pytest.raises(ValueError):
        dataset_summary([_row(0)], [0], max_imbalance=0.5)


def test_cli_writes_json(tmp_path, capsys):
    csv_path = tmp_path / "veri.csv"
    lines = [",".join(CSV_BASLIK)]
    for i, label in enumerate([0, 0, 5, 5, 0, 5]):
        lines.append(",".join([str(label)] + [str(i / 10)] * OZELLIK_SAYISI))
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "ozet.json"
    main(["--data", str(csv_path), "--json-out", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["per_label"]["0"]["count"] == 3 and data["n"] == 6
    assert "Toplam satır: 6" in capsys.readouterr().out
