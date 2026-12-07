import pytest


@pytest.fixture
def csv_ventes(tmp_path):
    f = tmp_path / "ventes.csv"
    f.write_text("produit;montant\nA;10,5\nB;20,5\nC;29\n", encoding="utf-8")
    return f
